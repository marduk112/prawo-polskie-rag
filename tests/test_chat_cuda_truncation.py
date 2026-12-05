"""Krok 150: chat_cuda -- limit odpowiedzi z --max-tokens i ostrzeżenie o ucięciu (bez GPU: atrapy modelu i peft)."""

import sys
import types

import pytest
import torch

EOS = 2


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=None))  # peft nie jest instalowany na Macu
    monkeypatch.delitem(sys.modules, "chat_cuda", raising=False)
    import chat_cuda

    monkeypatch.setattr(chat_cuda, "search_with_history", lambda *a, **k: [])
    yield chat_cuda
    sys.modules.pop("chat_cuda", None)


class Inputs(dict):
    def to(self, device):
        return self


class Tokenizer:
    eos_token_id = EOS
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return Inputs(input_ids=torch.tensor([[5, 6, 7]]))

    def decode(self, tokens, **kwargs):
        return "Odpowiedź"


class Model:
    device = "cpu"
    generation_config = types.SimpleNamespace(eos_token_id=[EOS, 3])

    def __init__(self, new_tokens):
        self.new_tokens, self.limit = new_tokens, None

    def generate(self, input_ids, max_new_tokens, **kwargs):
        self.limit = max_new_tokens
        return torch.cat([input_ids, torch.tensor([self.new_tokens])], dim=1)


class Rag:
    domain = "kadry_i_place"


class Files:
    def search(self, question, top_k=3):
        return []


def ask(cuda, new_tokens, history, **kwargs):
    model = Model(new_tokens)
    text = cuda.answer(model, Tokenizer(), Rag(), Files(), history, "pytanie", 8, expand_query_enabled=False, **kwargs)
    return model, text


def test_answer_that_hits_the_limit_gets_notice_outside_history(cuda):
    history = []
    _, text = ask(cuda, [9, 9, 9, 9], history, max_tokens=4)
    assert text.startswith("Odpowiedź\n\n[UWAGA: odpowiedź ucięta") and "(4)" in text
    assert history[-1]["content"] == "Odpowiedź"


@pytest.mark.parametrize("new_tokens", [[9, 9], [9, 9, 9, EOS], [9, 9, 9, 3]])
def test_finished_answer_has_no_notice(cuda, new_tokens):
    _, text = ask(cuda, new_tokens, [], max_tokens=4)
    assert text == "Odpowiedź"


def test_default_limit_is_passed_to_generate(cuda):
    model, _ = ask(cuda, [9, EOS], [])
    assert model.limit == cuda.DEFAULT_MAX_TOKENS == 1000
