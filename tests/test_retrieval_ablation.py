"""Testy czystej logiki scripts/eval_retrieval_ablation.py (bez modeli i indeksów)."""

from eval_retrieval_ablation import best_rank, extra_queries_for, markdown_table, summarize, variant_index
from rag_search import RagIndex


def _row(case_id, max_rank, **ranks):
    return {"id": case_id, "max_rank": max_rank, "ranks": ranks}


def test_summarize_counts_and_mrr():
    rows = [
        _row("a", 8, cos=1, cos_rerank=4),
        _row("b", 3, cos=10, cos_rerank=2),
        _row("c", 8, cos=None, cos_rerank=None),
    ]
    s = summarize(rows)

    assert s["n"] == 3
    assert s["variants"]["cos"] == {"top1": 1, "top3": 1, "top8": 1, "ok": 1, "mrr": round((1 + 0.1) / 3, 3)}
    assert s["variants"]["cos_rerank"]["ok"] == 2
    step = next(x for x in s["steps"] if x["from"] == "cos" and x["to"] == "cos_rerank")
    assert (step["better"], step["worse"], step["gained"], step["lost"]) == (1, 1, 1, 0)


def test_summarize_outside_pool_is_worse_than_any_rank():
    s = summarize([_row("a", 8, cos=60, cos_rerank=None)])
    step = s["steps"][0]
    assert (step["better"], step["worse"]) == (0, 1)


def test_markdown_table_lists_every_variant_of_the_run():
    s = summarize([_row("a", 8, cos=1, cos_rerank=1)])
    table = markdown_table(s)
    assert "sam kosinus" in table and "+ reranker" in table
    assert "n = 1" in table


def test_variant_index_disables_stages_without_touching_original():
    idx = RagIndex.__new__(RagIndex)
    idx.cross_encoder = object()
    idx.fuse = True
    idx.meta = []

    cos = variant_index(idx, rerank=False, fuse=False)

    assert cos.cross_encoder is None and cos.fuse is False
    assert cos.meta is idx.meta
    assert idx.cross_encoder is not None and idx.fuse is True


def test_extra_queries_skips_empty_and_identical_expansion():
    assert extra_queries_for("Pytanie?", "") is None
    assert extra_queries_for("Pytanie?", "  pytanie? ") is None
    assert extra_queries_for("Pytanie?", "Forma prawnicza") == ["Forma prawnicza"]


def test_best_rank_takes_the_best_of_accepted_articles():
    results = [{"act_short": "kp", "article": str(n)} for n in (5, 7, 9)]
    case = {"act_short": "kp", "article": "9", "accept": [["kp", "7"], ["kc", "1"]]}
    assert best_rank(results, case) == 2
    assert best_rank(results, {"act_short": "kp", "article": "9"}) == 3
    assert best_rank(results, {"act_short": "kc", "article": "1"}) is None
