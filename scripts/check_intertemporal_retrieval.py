"""
Pomiar wpływu dodatkowego wariantu zapytania o zasadę nieretroakcji (`prompt.INTERTEMPORAL_QUERY`, Krok 153)
na wyszukiwanie. Dla każdego przypadku z data/intertemporal_retrieval_cases.json liczy wyszukiwanie z prawdziwym
rozszerzaniem zapytania przez model w LM Studio (jak `chat_lmstudio.answer`) w dwóch wariantach -- bez i z dodatkowym
zapytaniem -- i porównuje:
  * `intertemporal`: rangę artykułu docelowego (np. KC art. 3) bez i z dodatkiem;
  * `distractor` (pytania ze słowami o zmianie przepisów, ale nie o stosowaniu prawa w czasie): czy 8 pierwszych
    wyników się zmieniło (które artykuły wypadły).
Wariant A (fuzja jako równorzędne zapytanie; odrzucony -- wypierał 2-3 artykuły z top-8) i B (ograniczone miejsca, `prompt.merge_intertemporal`) są tu stosowane ZAWSZE (niezależnie od wyzwalacza `looks_intertemporal`), a wynik wyzwalacza jest tylko
wypisywany -- żeby widzieć, co dodatek robi także tam, gdzie wyzwalacz by nie zadziałał.
Wymaga LM Studio z załadowanym modelem (jak check_qwen_answer_regressions.py) i indeksów RAG.

Użycie: python scripts/check_intertemporal_retrieval.py [--url ...] [--model ...]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat_lmstudio  # noqa: E402
from prompt import INTERTEMPORAL_QUERY, looks_intertemporal, merge_intertemporal  # noqa: E402
from rag_search import RagIndex  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent.parent / "data" / "intertemporal_retrieval_cases.json"
TOP = 60


def rank_of(results: list[dict], act: str, article: str) -> int | None:
    return next((i + 1 for i, r in enumerate(results) if r["act_short"] == act and r["article"] == article), None)


def labels(results: list[dict], n: int = 8) -> list[str]:
    return [f"{r['act_short']}:{r['article']}" for r in results[:n]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=chat_lmstudio.DEFAULT_URL)
    parser.add_argument("--model", default=None)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--cache", type=Path, default=None, help="Plik JSON z zapamiętanymi rozszerzeniami zapytań (przyspiesza powtórki)")
    args = parser.parse_args()
    model_id = args.model or chat_lmstudio.detect_model(args.url)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    cache_exp: dict[str, str] = json.loads(args.cache.read_text(encoding="utf-8")) if args.cache and args.cache.exists() else {}
    cache: dict[str, RagIndex] = {}
    shared = None
    changed = 0
    for c in cases:
        if c["domain"] not in cache:
            cache[c["domain"]] = RagIndex(
                domain=c["domain"], model=shared.model if shared else None, cross_encoder=shared.cross_encoder if shared else None
            )
            shared = shared or cache[c["domain"]]
        rag = cache[c["domain"]]
        key = f"{c['domain']}|{c['question']}"
        if key not in cache_exp:
            cache_exp[key] = chat_lmstudio.expand_query(
                args.url, model_id, c["question"], act_titles=rag.act_titles(), domain=rag.domain, reasoning_effort="low"
            ) or ""
            if args.cache:
                args.cache.write_text(json.dumps(cache_exp, ensure_ascii=False, indent=1), encoding="utf-8")
        expanded = cache_exp[key]
        base_extra = [expanded] if expanded and expanded.strip().lower() != c["question"].strip().lower() else []
        without = rag.search(c["question"], top_k=TOP, extra_queries=base_extra or None)
        fused = rag.search(c["question"], top_k=TOP, extra_queries=base_extra + [INTERTEMPORAL_QUERY])  # wariant A (odrzucony)
        # wariant B (produkcyjny): ograniczone miejsca, tak jak w prompt.search_with_history (top_k=8)
        with_ = merge_intertemporal(rag.search(c["question"], top_k=8, extra_queries=base_extra or None),
                                    rag.search(INTERTEMPORAL_QUERY, top_k=8))
        without8 = without[:8]
        cue = looks_intertemporal(c["question"])
        if c["kind"] == "intertemporal":
            print(f"[{c['id']}] cel {c['act_short']} art. {c['article']}: bez dodatku #{rank_of(without, c['act_short'], c['article'])}, "
                  f"fuzja (A) #{rank_of(fused, c['act_short'], c['article'])}, ograniczone miejsca (B) #{rank_of(with_, c['act_short'], c['article'])}; "
                  f"wyzwalacz={'TAK' if cue else 'nie'}", flush=True)
        else:
            a, b = labels(without), labels(with_)
            dropped = [x for x in a if x not in b]
            changed += bool(dropped)
            print(f"[{c['id']}] B: top-8 {'bez zmian' if not dropped else 'WYPADŁY: ' + ', '.join(dropped)}; wyzwalacz={'TAK' if cue else 'nie'}", flush=True)
    print(f"\nWabiki ze zmienionym top-8 (wariant B): {changed}")


if __name__ == "__main__":
    main()
