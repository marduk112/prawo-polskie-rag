"""
Czy drugi wariant zapytania w formie zdania "jak z ustawy" pomaga wyszukiwaniu? (Krok 155 -- wynik: za mały
zysk, NIE wdrożone.) 3 losowania na przypadek baterii; konfiguracje: A = obecne rozszerzenie, AB = obecne +
zdanie, B = samo zdanie.

    python scripts/eval_statute_query.py gen http://localhost:8000/v1 qwen3.8-27b 48   # serwer OpenAI-compatible
    python scripts/eval_statute_query.py rank                                          # embedder + reranker
    python scripts/eval_statute_query.py report                                        # tylko tabela z zapisanych rang
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_retrieval_ablation as ab  # noqa: E402

OUT = ab.OUT_DIR / "statute_expansions_qwen.json"
RANKS = ab.OUT_DIR / "statute_ranks.json"
DRAWS = 3
# Celowo bez przykładów i bez słów z przypadków, które dziś nie wchodzą (żeby nie stroić pod test).
STATUTE_SYSTEM = (
    "Napisz JEDNO zdanie tak, jak mógłby brzmieć przepis polskiej ustawy, który rozstrzyga sprawę z pytania "
    "użytkownika. Pisz językiem i słownictwem ustawy (nazwy organów, instytucji i czynności), w formie twierdzącej, "
    "a nie jako pytanie. Nie podawaj numerów artykułów, kwot ani terminów. Zwróć WYŁĄCZNIE to zdanie."
)


def generate(url, model, workers, limit=None):
    import chat_lmstudio as c
    cases = ab.load_cases(None)[:limit]
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    titles = {d: ab.act_titles_for(d) for d in {x["domain"] for x in cases}}

    def one(job):
        case, style, _ = job
        t, d, q = titles[case["domain"]], case["domain"], case["question"]
        if style == "exp":  # dokładnie produkcja
            return c.expand_query(url, model, q, act_titles=t, domain=d, reasoning_effort="low")
        msgs = c.build_query_expansion_messages(q, act_titles=t, domain=d)
        payload = {"model": model, "messages": [{"role": "system", "content": STATUTE_SYSTEM}, msgs[1]],
                   "max_tokens": 800, "temperature": 0.2, "reasoning_effort": "low",
                   "chat_template_kwargs": {"reasoning_effort": "low"}}
        text = c.post_chat(url, payload, timeout=600)["content"].strip()
        if not text:
            payload["max_tokens"] = c.EMPTY_EXPANSION_RETRY_MAX_TOKENS
            text = c.post_chat(url, payload, timeout=600)["content"].strip()
        return text

    jobs = [(x, s, i) for x in cases for s in ("exp", "statute") for i in range(DRAWS)
            if f"{x['id']}|{s}|{i}" not in data]
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, j): f"{j[0]['id']}|{j[1]}|{j[2]}" for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                data[futures[f]] = f.result()
            except Exception as e:
                failed += 1
                print("BŁĄD", futures[f], e, flush=True)
                continue
            if n % 20 == 0 or n == len(jobs):
                OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
                print(f"{n}/{len(jobs)}", flush=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print("KONIEC, zapisane", len(data), "błędy", failed, "puste", sum(not v for v in data.values()))


def rank():
    from rag_search import RagIndex, RERANK_CANDIDATE_POOL, release_accelerator_cache
    cases = ab.load_cases(None)
    data = json.loads(OUT.read_text())
    shared, rows = None, []
    for domain in sorted({x["domain"] for x in cases}):
        idx = RagIndex(domain=domain, model=shared.model if shared else None,
                       cross_encoder=shared.cross_encoder if shared else None)
        shared = idx
        for x in (c for c in cases if c["domain"] == domain):
            ranks = {"A": [], "AB": [], "B": []}
            for i in range(DRAWS):
                e, s = data[f"{x['id']}|exp|{i}"], data[f"{x['id']}|statute|{i}"]
                for name, parts in (("A", [e]), ("AB", [e, s]), ("B", [s])):
                    extra = [q for p in parts for q in (ab.extra_queries_for(x["question"], p) or [])]
                    res = idx.search(x["question"], top_k=2 * RERANK_CANDIDATE_POOL, extra_queries=extra or None,
                                     candidate_pool=RERANK_CANDIDATE_POOL)
                    ranks[name].append(ab.rank_of(res, x["act_short"], x["article"]))
            rows.append({"id": x["id"], "ranks": ranks})
            release_accelerator_cache()
        print(domain, "gotowe", len(rows), flush=True)
        RANKS.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    report(rows)


def report(rows):
    hit = lambda r, k=8: r is not None and r <= k
    print(f"\nWYNIK (n={len(rows)}, {DRAWS} losowania)")
    for name in ("A", "AB", "B"):
        per = [sum(hit(r["ranks"][name][i]) for r in rows) for i in range(DRAWS)]
        top1 = sum(hit(k, 1) for r in rows for k in r["ranks"][name]) / DRAWS
        mrr = sum(1 / k for r in rows for k in r["ranks"][name] if k) / DRAWS / len(rows)
        print(f"{name:3} top8 per losowanie {per} średnio {sum(per)/DRAWS:.1f}; top1 {top1:.1f}; MRR {mrr:.3f}")
    n = {name: {r["id"]: sum(hit(k) for k in r["ranks"][name]) for r in rows} for name in ("A", "AB", "B")}
    for name in ("AB", "B"):
        up = [(i, n["A"][i], n[name][i]) for i in n["A"] if n[name][i] > n["A"][i]]
        down = [(i, n["A"][i], n[name][i]) for i in n["A"] if n[name][i] < n["A"][i]]
        print(f"\n{name} vs A: lepiej {len(up)}: {up}\n{name} vs A: gorzej {len(down)}: {down}")
    print("\nZawsze poza top-8 w A:", [i for i, v in n["A"].items() if v == 0])


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        generate(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif sys.argv[1] == "rank":
        rank()
    else:
        report(json.loads(RANKS.read_text(encoding="utf-8")))
