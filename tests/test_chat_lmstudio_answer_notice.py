"""Krok 144: pusta albo urwana odpowiedź modelu nie może przejść po cichu."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import chat_lmstudio as c  # noqa: E402


class DummyRag:
    domain = "kadry_i_place"
    domains = ["kadry_i_place"]


class DummyFiles:
    def search(self, question, top_k=3):
        return []


def ask(monkeypatch, content, finish_reason, history):
    monkeypatch.setattr(
        c, "post_chat", lambda *a, **k: {"content": content, "reasoning": "", "finish_reason": finish_reason, "usage": {}}
    )
    monkeypatch.setattr(c, "search_with_history", lambda *a, **k: [])
    return c.answer("http://x/v1", "qwen", DummyRag(), DummyFiles(), history, "pytanie", 8,
                    expand_query_enabled=False, max_tokens=3000, reasoning_effort="low")


def test_truncated_answer_gets_notice_that_stays_out_of_history(monkeypatch):
    history = []
    text = ask(monkeypatch, "Urwana odpowiedź", "length", history)
    assert text.startswith("Urwana odpowiedź" + c.TRUNCATION_NOTICE_PREFIX) and "3000" in text
    assert history[-1]["content"] == "Urwana odpowiedź"


def test_citation_outside_context_gets_notice_that_stays_out_of_history(monkeypatch):
    history = []
    text = ask(monkeypatch, "Zgodnie z art. 188 KP.", "stop", history)  # wyszukiwanie zwraca tu pustą listę
    assert text.startswith("Zgodnie z art. 188 KP.\n\n[UWAGA: odpowiedź przywołuje przepisy") and "art. 188." in text
    assert history[-1]["content"] == "Zgodnie z art. 188 KP."


def test_complete_answer_has_no_notice(monkeypatch):
    assert ask(monkeypatch, "Pełna odpowiedź", "stop", []) == "Pełna odpowiedź"


def test_empty_answer_raises_and_leaves_history_untouched(monkeypatch):
    history = []
    with pytest.raises(RuntimeError, match="pustą odpowiedź"):
        ask(monkeypatch, "  ", "length", history)
    assert history == []
