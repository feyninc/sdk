import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from feyn import FeynError
from feyn.trace import Client

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(monkeypatch: pytest.MonkeyPatch, handler: Handler, project: str | None = "inbox") -> Client:
    original = httpx.Client.__init__

    def init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    return Client(project, api_key="fn_test", base_url="https://api.example")


class Recorder:
    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.response = response

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.response is not None:
            return httpx.Response(200, json=self.response)
        body = json.loads(request.content)
        return httpx.Response(202, json={"id": body.get("traceKey")})

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def test_project_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEYN_PROJECT", raising=False)
    with pytest.raises(FeynError) as caught:
        Client(api_key="fn_test")
    assert caught.value.code == "missing_project"


def test_project_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FEYN_PROJECT", "from-env")
    assert Client(api_key="fn_test").project == "from-env"


def test_write_sends_api_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    started = datetime(2026, 12, 1, tzinfo=UTC)
    key = client.write(
        "run_1:decide",
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        started_at=started,
        completed_at=started.timestamp() + 0.5,
        model="gpt-5",
        output="hello",
        cost_usd=0.001,
        latency_ms=500,
        status=200,
        metadata={"customer": "acme", "retry": 1},
    )
    assert key == "run_1:decide"
    request = recorder.requests[0]
    assert (request.method, request.url.path) == ("POST", "/v1/traces")
    assert request.headers["x-feyn-project"] == "inbox"
    assert recorder.body() == {
        "traceKey": "run_1:decide",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        "startedAt": 1796083200000,
        "completedAt": 1796083200500,
        "modelKey": "gpt-5",
        "output": "hello",
        "cost": 0.001,
        "latency": 500,
        "status": 200,
        "metadata": {"customer": "acme", "retry": 1},
    }


def test_write_omits_unset_fields_and_defaults_start(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    client.write("k", [{"role": "user", "content": "hi"}])
    body = recorder.body()
    assert set(body) == {"traceKey", "messages", "startedAt"}
    assert abs(body["startedAt"] - datetime.now(UTC).timestamp() * 1000) < 60_000


def test_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    client.score("k", "correct", True)
    client.delete_score("k", "correct")
    assert [(r.method, r.url.path) for r in recorder.requests] == [
        ("POST", "/v1/scores"),
        ("DELETE", "/v1/scores"),
    ]
    assert recorder.body(0) == {"traceKey": "k", "name": "correct", "value": True}
    assert recorder.body(1) == {"traceKey": "k", "name": "correct"}


def test_batch_splits_at_5000(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(200, json={"traces": len(body["traces"]), "scores": len(body["scores"])})

    seen: list[httpx.Request] = []
    client = make_client(monkeypatch, lambda r: seen.append(r) or handler(r))
    traces = [{"trace_key": f"t{i}", "messages": [{"role": "user", "content": "x"}]} for i in range(4_999)]
    scores = [(f"t{i}", "correct", i % 2 == 0) for i in range(3)]
    assert client.write_batch(traces, scores) == {"traces": 4_999, "scores": 3}
    assert [len(json.loads(r.content)["traces"]) + len(json.loads(r.content)["scores"]) for r in seen] == [
        5_000,
        2,
    ]
    assert json.loads(seen[1].content)["scores"][-1] == {"traceKey": "t2", "name": "correct", "value": True}
    assert json.loads(seen[0].content)["traces"][0]["traceKey"] == "t0"


class FakeMessage:
    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        data = {"role": "assistant", "content": "notify", "tool_calls": None, "reasoning_content": "because"}
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class FakeCompletion:
    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        return {"model": "gpt-5-2026", "choices": [{"message": FakeMessage().model_dump(exclude_none)}]}


def test_start_records_openai_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    with client.start(
        "k", [{"role": "user", "content": "triage"}], model="gpt-5", metadata={"wf": "1"}
    ) as run:
        run.complete(FakeCompletion(), cost_usd=0.002)
    body = recorder.body()
    assert body["messages"] == [
        {"role": "user", "content": "triage"},
        {"role": "assistant", "content": "notify", "reasoning_content": "because"},
    ]
    assert (body["modelKey"], body["output"], body["reasoning"], body["cost"], body["status"]) == (
        "gpt-5",
        "notify",
        "because",
        0.002,
        200,
    )
    assert body["metadata"] == {"wf": "1"}
    assert body["latency"] >= 0
    assert body["completedAt"] >= body["startedAt"]


def test_start_without_response(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    with client.start("k", [{"role": "user", "content": "q"}]) as run:
        run.complete(output="a", messages=[{"role": "assistant", "content": "a"}])
    assert recorder.body()["messages"][-1] == {"role": "assistant", "content": "a"}
    assert recorder.body()["output"] == "a"


class RateLimited(Exception):
    status_code = 429


def test_start_writes_trace_when_call_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder()
    client = make_client(monkeypatch, recorder)
    with pytest.raises(RateLimited), client.start("k", [{"role": "user", "content": "q"}]):
        raise RateLimited
    assert recorder.body()["status"] == 429
    with pytest.raises(ValueError), client.start("k2", [{"role": "user", "content": "q"}]):
        raise ValueError
    assert "status" not in recorder.body()


def test_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client(
        monkeypatch,
        lambda r: httpx.Response(
            400, json={"error": {"message": "Project not found", "type": "invalid_request_error"}}
        ),
    )
    with pytest.raises(FeynError) as caught:
        client.write("k", [])
    assert (caught.value.status, caught.value.message) == (400, "Project not found")
