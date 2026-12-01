import json

import httpx
import pytest

pytest.importorskip("mcp")

from feyn import mcp


@pytest.fixture
def api(monkeypatch):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/tune/runs" and request.method == "POST":
            body = json.loads(request.content)
            if body["base_model"] == "nope":
                error = {"message": "unknown model", "code": "unknown_model", "hint": "list models"}
                return httpx.Response(400, json={"error": error})
            return httpx.Response(201, json={"id": "run_1", "status": "ready"})
        if request.url.path == "/v1/tune/runs/run_1/metrics":
            return httpx.Response(200, json={"items": [{"seq": 1, "event": "eval"}], "next": None})
        return httpx.Response(200, json={"models": [{"name": "Qwen/Qwen3.5-9B"}]})

    monkeypatch.setenv("FEYN_API_KEY", "fn_test")
    monkeypatch.setenv("FEYN_BASE_URL", "https://api.example")
    original = httpx.Client.__init__

    def init(self, *args, **kwargs):
        original(self, *args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    monkeypatch.setattr(mcp, "_api", None)
    return requests


def test_list_models(api):
    assert mcp.tune_list_models() == {"models": [{"name": "Qwen/Qwen3.5-9B"}]}


def test_start_job_returns_its_idempotency_key(api):
    result = mcp.tune_start_job("Qwen/Qwen3.5-9B", dataset_url="https://x/chats.jsonl", idempotency_key="k1")
    assert result == {"id": "run_1", "status": "ready", "idempotency_key": "k1"}
    body = json.loads(api[-1].content)
    assert "budget_usd" not in body
    assert body["job"]["dataset_url"] == "https://x/chats.jsonl"
    assert api[-1].headers["idempotency-key"] == "k1"


def test_errors_are_returned_not_raised(api):
    result = mcp.tune_start_job("nope", idempotency_key="k2")
    assert result["error"] == {
        "status": 400,
        "code": "unknown_model",
        "reason": "unknown model",
        "hint": "list models",
    }
    assert result["idempotency_key"] == "k2"
