"""chat_lmstudio.detect_model (Krok 148): wybór modelu bez --model. LM Studio w /v1/models
zwraca też modele tylko pobrane, więc liczy się natywne /api/v1/models."""

import pytest
import requests

import chat_lmstudio

BASE = "http://localhost:1234/v1"
NATIVE = "http://localhost:1234/api/v1/models"
OPENAI = f"{BASE}/models"


class Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.ok = payload, status, status < 400

    def json(self):
        return self.payload

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(str(self.status_code))


def serve(monkeypatch, responses):
    monkeypatch.setattr(chat_lmstudio.requests, "get", lambda url, **kw: responses[url])


def model(key, *instances, type_="llm"):
    return {"type": type_, "key": key, "loaded_instances": [{"id": i} for i in instances]}


def test_picks_loaded_instance_not_first_downloaded(monkeypatch):
    serve(monkeypatch, {NATIVE: Resp({"models": [
        model("duzy-pobrany"),
        model("embed", "embed", type_="embedding"),
        model("bielik", "moj-test"),
    ]})})
    assert chat_lmstudio.detect_model(BASE) == "moj-test"


def test_nothing_loaded_is_an_error_not_a_download_pick(monkeypatch):
    serve(monkeypatch, {NATIVE: Resp({"models": [model("duzy-pobrany")]})})
    with pytest.raises(RuntimeError, match="lms load"):
        chat_lmstudio.detect_model(BASE)


def test_server_without_native_api_falls_back_to_openai_list(monkeypatch):
    serve(monkeypatch, {NATIVE: Resp({}, status=404), OPENAI: Resp({"data": [{"id": "vllm-model"}]})})
    assert chat_lmstudio.detect_model(BASE) == "vllm-model"


def test_unreachable_server_gives_actionable_error(monkeypatch):
    def get(url, **kw):
        raise requests.ConnectionError("nic tu nie słucha")

    monkeypatch.setattr(chat_lmstudio.requests, "get", get)
    with pytest.raises(RuntimeError, match="Start Server"):
        chat_lmstudio.detect_model(BASE)
