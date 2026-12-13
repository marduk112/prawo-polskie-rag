"""Krok 157: literówka w komendzie ("/nowe") nie może trafić do modelu jako pytanie."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import chat_lmstudio as c  # noqa: E402
from prompt import unknown_command_notice  # noqa: E402


@pytest.mark.parametrize("text", ["/nowe", "/plik", "/pomoc", "/Data 2015-01-01"])
def test_unknown_command_is_reported(text):
    notice = unknown_command_notice(text)
    assert notice and text.split()[0] in notice and "/nowy" in notice


@pytest.mark.parametrize("text", ["Ile dni urlopu?", "Czy 1/2 etatu daje pełny urlop?"])
def test_ordinary_question_passes(text):
    assert unknown_command_notice(text) is None


def test_loop_does_not_send_unknown_command_to_model(monkeypatch, capsys):
    class Rag:
        model = None

        def __init__(self, **kwargs):
            pass

    asked = []
    lines = iter(["/nowe", "/nowy", "pytanie"])

    def fake_input(prompt=""):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(c, "RagIndex", Rag)
    monkeypatch.setattr(c, "SessionFileIndex", lambda model: None)
    monkeypatch.setattr(c, "answer", lambda *a, **k: asked.append(a[5]) or "odp")
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(sys, "argv", ["chat_lmstudio.py", "--model", "test-model"])

    c.main()

    assert asked == ["pytanie"]
    assert "Nieznana komenda: /nowe" in capsys.readouterr().out
