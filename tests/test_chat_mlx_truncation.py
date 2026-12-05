"""Krok 151: chat.py (MLX) -- ostrzeżenie o ucięciu odpowiedzi (atrapa stream_generate, bez modelu)."""

import importlib.util
import sys
import types
from unittest.mock import MagicMock

import pytest

# Jak w test_chat_adapter_guard.py: bez MLX (Linux w CI) podstawiamy atrapy.
if "mlx" not in sys.modules and importlib.util.find_spec("mlx") is None:
    for name in ("mlx", "mlx.utils", "mlx_lm", "mlx_lm.tuner", "mlx_lm.tuner.lora"):
        sys.modules.setdefault(name, MagicMock())

import chat  # noqa: E402


class Rag:
    domain = "kadry_i_place"
    domains = ["kadry_i_place"]


class Files:
    def search(self, question, top_k=3):
        return []


def ask(monkeypatch, finish_reason, history, verbose=False):
    def fake_stream(model, tokenizer, prompt, max_tokens):
        for part, reason in (("Odpo", None), ("wiedź", finish_reason)):
            yield types.SimpleNamespace(
                text=part, finish_reason=reason, prompt_tokens=1, prompt_tps=1.0,
                generation_tokens=2, generation_tps=1.0, peak_memory=1.0,
            )

    monkeypatch.setattr(chat, "stream_generate", fake_stream)
    monkeypatch.setattr(chat, "search_with_history", lambda *a, **k: [])
    return chat.answer(None, MagicMock(), Rag(), Files(), history, "pytanie", 8, verbose=verbose,
                       expand_query_enabled=False, max_tokens=40)


def test_truncated_answer_gets_notice_outside_history(monkeypatch):
    history = []
    text = ask(monkeypatch, "length", history)
    assert text.startswith("Odpowiedź\n\n[UWAGA: odpowiedź ucięta") and "(40)" in text
    assert history[-1]["content"] == "Odpowiedź"


def test_finished_answer_has_no_notice(monkeypatch):
    assert ask(monkeypatch, "stop", []) == "Odpowiedź"


@pytest.mark.parametrize("finish_reason, expected", [("length", True), ("stop", False)])
def test_single_prompt_mode_prints_answer_and_notice(monkeypatch, capsys, finish_reason, expected):
    ask(monkeypatch, finish_reason, [], verbose=True)
    out = capsys.readouterr().out
    assert "Odpowiedź" in out and ("[UWAGA: odpowiedź ucięta" in out) is expected
