"""
Co daje każda warstwa wyszukiwania: ablacja na baterii referencyjnej
(data/expand_query_reference_cases.json), Krok 154.

Sześć wariantów na TYCH SAMYCH rozszerzeniach zapytań:
{bez rozszerzenia, z rozszerzeniem} x {sam kosinus, + reranker, + reranker + fuzja RRF}.
Ostatni (z rozszerzeniem, reranker, RRF) to ścieżka produkcyjna.

Dwie fazy, żeby model językowy i modele wyszukiwania nie siedziały w pamięci naraz:
    python scripts/eval_retrieval_ablation.py expand   # LM Studio, wynik zapisywany po każdym przypadku
    lms unload --all
    python scripts/eval_retrieval_ablation.py rank     # tylko embedder + reranker

`rank` wymaga zbudowanych indeksów wszystkich dziedzin. Dziedzina każdego przypadku jest
brana z danych (bez routera).
"""

import argparse
import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_search import RERANK_CANDIDATE_POOL, RagIndex, index_paths, release_accelerator_cache  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "data" / "expand_query_reference_cases.json"
OUT_DIR = ROOT / "data" / "retrieval_ablation"
EXPANSIONS_PATH = OUT_DIR / "expansions_qwen.json"
RESULT_PATH = OUT_DIR / "result.json"
CANDIDATE_POOL = 2 * RERANK_CANDIDATE_POOL  # tak jak check_expand_query_regressions.py

# (nazwa, z rozszerzeniem, reranker, fuzja RRF)
VARIANTS = [
    ("cos", False, False, False),
    ("cos_rerank", False, True, False),
    ("cos_rerank_rrf", False, True, True),
    ("exp_cos", True, False, False),
    ("exp_cos_rerank", True, True, False),
    ("exp_cos_rerank_rrf", True, True, True),
]
LABELS = {
    "cos": "sam kosinus",
    "cos_rerank": "+ reranker",
    "cos_rerank_rrf": "+ reranker + RRF",
    "exp_cos": "rozszerzenie, sam kosinus",
    "exp_cos_rerank": "rozszerzenie + reranker",
    "exp_cos_rerank_rrf": "rozszerzenie + reranker + RRF (produkcja)",
}
# Porównania parami: co zmienia dołożenie jednej warstwy.
STEPS = [
    ("cos", "cos_rerank"),
    ("cos_rerank", "cos_rerank_rrf"),
    ("cos_rerank_rrf", "exp_cos_rerank_rrf"),
    ("cos", "exp_cos"),
    ("exp_cos", "exp_cos_rerank"),
    ("exp_cos_rerank", "exp_cos_rerank_rrf"),
    ("cos", "exp_cos_rerank_rrf"),
]


def variant_index(idx: RagIndex, rerank: bool, fuse: bool) -> RagIndex:
    """Płytka kopia indeksu (te same embeddingi i modele) z wyłączonymi etapami."""
    v = copy.copy(idx)
    if not rerank:
        v.cross_encoder = None
    v.fuse = fuse
    return v


def extra_queries_for(question: str, expansion: str) -> list[str] | None:
    """Jak w produkcji: puste albo identyczne z pytaniem rozszerzenie jest pomijane."""
    if expansion and expansion.strip().lower() != question.strip().lower():
        return [expansion]
    return None


def rank_of(results: list[dict], act_short: str, article: str) -> int | None:
    for i, r in enumerate(results):
        if r["act_short"] == act_short and r["article"] == article:
            return i + 1
    return None


def best_rank(results: list[dict], case: dict) -> int | None:
    """Najlepsza (najniższa) ranga spośród artykułu głównego i dopuszczalnych z `accept` ([[ustawa, artykuł], ...])."""
    targets = [(case["act_short"], case["article"]), *map(tuple, case.get("accept", []))]
    ranks = [r for r in (rank_of(results, act, art) for act, art in targets) if r is not None]
    return min(ranks, default=None)


def rank_case(idx: RagIndex, case: dict, expansion: str) -> dict[str, int | None]:
    ranks = {}
    for name, use_expansion, rerank, fuse in VARIANTS:
        results = variant_index(idx, rerank, fuse).search(
            case["question"],
            top_k=CANDIDATE_POOL,
            extra_queries=extra_queries_for(case["question"], expansion) if use_expansion else None,
            candidate_pool=RERANK_CANDIDATE_POOL,
        )
        ranks[name] = best_rank(results, case)
    return ranks


def summarize(rows: list[dict]) -> dict:
    """`rows`: [{"id", "max_rank", "ranks": {wariant: ranga|None}}]. Ranga None = poza pulą."""
    n = len(rows)
    if not n:
        return {"n": 0, "variants": {}, "steps": []}

    def within(rank: int | None, limit: int) -> bool:
        return rank is not None and rank <= limit

    variants = {}
    for name in rows[0]["ranks"]:
        ranks = [r["ranks"][name] for r in rows]
        variants[name] = {
            "top1": sum(within(k, 1) for k in ranks),
            "top3": sum(within(k, 3) for k in ranks),
            "top8": sum(within(k, 8) for k in ranks),
            "ok": sum(within(r["ranks"][name], r["max_rank"]) for r in rows),
            "mrr": round(sum(1.0 / k for k in ranks if k is not None) / n, 3),
        }

    steps = []
    for before, after in STEPS:
        if before not in variants or after not in variants:
            continue
        better = worse = gained = lost = 0
        for r in rows:
            a, b = r["ranks"][before], r["ranks"][after]
            a_num = a if a is not None else float("inf")
            b_num = b if b is not None else float("inf")
            better += b_num < a_num
            worse += b_num > a_num
            gained += within(b, r["max_rank"]) and not within(a, r["max_rank"])
            lost += within(a, r["max_rank"]) and not within(b, r["max_rank"])
        steps.append({"from": before, "to": after, "better": better, "worse": worse, "gained": gained, "lost": lost})
    return {"n": n, "variants": variants, "steps": steps}


def markdown_table(summary: dict) -> str:
    lines = [
        f"n = {summary['n']}",
        "",
        f"| wariant | top-1 | top-3 | top-8 | w progu przypadku | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in summary["variants"].items():
        lines.append(f"| {LABELS[name]} | {v['top1']} | {v['top3']} | {v['top8']} | {v['ok']} | {v['mrr']:.3f} |")
    lines.append("")
    lines.append("| krok | ranga lepsza | ranga gorsza | wchodzi w próg | wypada z progu |")
    lines.append("|---|---|---|---|---|")
    for s in summary["steps"]:
        lines.append(
            f"| {LABELS[s['from']]} -> {LABELS[s['to']]} | {s['better']} | {s['worse']} | {s['gained']} | {s['lost']} |"
        )
    return "\n".join(lines)


def load_cases(domain: str | None, path: Path | None = None) -> list[dict]:
    cases = json.loads((path or CASES_PATH).read_text(encoding="utf-8"))
    if domain:
        cases = [c for c in cases if c["domain"] == domain]
        if not cases:
            raise SystemExit(f"Brak przypadków dla domain={domain!r}")
    return cases


def act_titles_for(domain: str) -> list[str]:
    """To samo co RagIndex.act_titles(), bez ładowania modeli."""
    meta = json.loads(index_paths(domain)[1].read_text(encoding="utf-8"))
    return sorted({m["act_title"] for m in meta})


def run_expand(cases: list[dict], url: str, model: str | None, out: Path, workers: int) -> None:
    import chat_lmstudio

    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"model": None, "expansions": {}}
    model_id = model or chat_lmstudio.detect_model(url)
    if data["model"] not in (None, model_id):
        raise SystemExit(f"{out} zawiera rozszerzenia modelu {data['model']!r}, a załadowany jest {model_id!r}.")
    data["model"] = model_id
    out.parent.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if c["id"] not in data["expansions"]]
    titles = {d: act_titles_for(d) for d in {c["domain"] for c in todo}}

    def expand(case: dict) -> str:
        return chat_lmstudio.expand_query(
            url, model_id, case["question"], act_titles=titles[case["domain"]], domain=case["domain"],
            reasoning_effort="low",
        )

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(expand, c): c["id"] for c in todo}
        # Zapis tylko z wątku głównego, po każdym przypadku -- przerwany przebieg można wznowić.
        for i, future in enumerate(as_completed(futures), 1):
            case_id = futures[future]
            try:
                data["expansions"][case_id] = future.result()
            except Exception as e:  # jeden błąd HTTP nie może przerwać pozostałych
                failed.append(case_id)
                print(f"BŁĄD {case_id}: {e}", flush=True)
                continue
            out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{i}/{len(todo)}] {case_id}", flush=True)
    if failed:
        raise SystemExit(f"Nieudane: {len(failed)} -- uruchom `expand` ponownie, zrobi tylko brakujące.")


def run_rank(cases: list[dict], expansions_path: Path, out: Path) -> None:
    data = json.loads(expansions_path.read_text(encoding="utf-8"))
    expansions = data["expansions"]
    missing = [c["id"] for c in cases if c["id"] not in expansions]
    if missing:
        raise SystemExit(f"Brak rozszerzeń dla {len(missing)} przypadków (np. {missing[:3]}) -- najpierw faza `expand`.")

    rows = []
    shared: RagIndex | None = None
    for domain in sorted({c["domain"] for c in cases}):
        idx = RagIndex(
            domain=domain,
            model=shared.model if shared else None,
            cross_encoder=shared.cross_encoder if shared else None,
        )
        shared = idx
        for case in (c for c in cases if c["domain"] == domain):
            rows.append(
                {
                    "id": case["id"],
                    "domain": domain,
                    "max_rank": case["max_acceptable_rank"],
                    "ranks": rank_case(idx, case, expansions[case["id"]]),
                }
            )
            release_accelerator_cache()
        print(f"{domain}: gotowe ({len(rows)}/{len(cases)})", flush=True)

    summary = summarize(rows)
    empty = sum(not expansions[c["id"]].strip() for c in cases)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"expansion_model": data["model"], "empty_expansions": empty, "summary": summary, "rows": rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nModel rozszerzeń: {data['model']}, puste rozszerzenia: {empty}\n")
    print(markdown_table(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["expand", "rank"])
    parser.add_argument("--domain", default=None, help="Ogranicz do jednej dziedziny (próba)")
    parser.add_argument("--url", default=None, help="Adres LM Studio (faza expand)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=3, help="Równoległe zapytania w fazie expand")
    parser.add_argument("--cases", type=Path, default=None, help="Inny zbiór przypadków (np. data/fresh_questions_cases.json)")
    parser.add_argument("--expansions", type=Path, default=EXPANSIONS_PATH)
    parser.add_argument("--out", type=Path, default=RESULT_PATH, help="Plik z wynikiem fazy rank")
    args = parser.parse_args()
    cases = load_cases(args.domain, args.cases)
    if args.phase == "expand":
        import chat_lmstudio

        run_expand(cases, args.url or chat_lmstudio.DEFAULT_URL, args.model, args.expansions, args.workers)
    else:
        run_rank(cases, args.expansions, args.out)


if __name__ == "__main__":
    main()
