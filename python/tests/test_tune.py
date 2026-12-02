import json
from pathlib import Path
from typing import Any, Never

import httpx
import pytest

from feyn import FeynError, tune
from feyn.tune.recipes.data import load_conversations, normalize_conversation, split_heldout


class FakeGateway:
    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.requests: list[httpx.Request] = []
        self.polls = 0
        self.pushed: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.headers.get("authorization") != "Bearer fn_test":
            return httpx.Response(401, json={"error": {"message": "invalid API key", "type": "auth_error"}})
        if path == "/v1/tune/runs" and request.method == "POST":
            body = json.loads(request.content)
            if body.get("budget_usd", 1) <= 0:
                return httpx.Response(
                    400, json={"error": {"message": "budget", "code": "invalid_budget", "hint": "set it"}}
                )
            run = {
                "id": f"run_{len(self.runs) + 1}",
                "status": "provisioning",
                "stage": "installing",
                "base_model": body["base_model"],
                "lora_rank": body["lora_rank"],
                "tinker_base_url": f"https://api.example/v1/tune/runs/run_{len(self.runs) + 1}",
                "idempotency_key": request.headers["idempotency-key"],
            }
            self.runs[run["id"]] = run
            return httpx.Response(201, json=run)
        if path.startswith("/v1/tune/runs/") and path.endswith("/stop"):
            run = self.runs[path.split("/")[4]]
            run["status"] = "stopped"
            return httpx.Response(200, json=run)
        if path.endswith("/metrics") and request.method == "POST":
            items = json.loads(request.content)["items"]
            self.pushed += items
            return httpx.Response(200, json={"inserted": len(items), "last_seq": len(self.pushed)})
        if path.endswith("/metrics"):
            after = int(request.url.params["after"])
            items = [{"seq": i, "event": "train"} for i in range(after + 1, min(after + 3, 6))]
            last = int(items[-1]["seq"])
            return httpx.Response(200, json={"items": items, "next": last if last < 5 else None})
        if path.startswith("/v1/tune/runs/"):
            run = self.runs[path.split("/")[4]]
            self.polls += 1
            if self.polls >= 2:
                run.update(status="ready", stage="ready")
            return httpx.Response(200, json=run)
        return httpx.Response(404, json={"error": {"message": "not found"}})


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> "FakeGateway":
    fake = FakeGateway()
    monkeypatch.setenv("FEYN_API_KEY", "fn_test")
    monkeypatch.setenv("FEYN_BASE_URL", "https://api.example")
    original = httpx.Client.__init__

    def init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, transport=httpx.MockTransport(fake), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    monkeypatch.setattr("time.sleep", lambda _: None)
    return fake


def test_create_run_sends_budget_and_idempotency_key(gateway: FakeGateway) -> None:
    run = tune.Client().create_run("Qwen/Qwen3.5-9B", budget_usd=5, idempotency_key="k1")
    assert run.id == "run_1" and run.status == "provisioning"
    request = gateway.requests[-1]
    assert request.headers["idempotency-key"] == "k1"
    assert json.loads(request.content) == {"base_model": "Qwen/Qwen3.5-9B", "budget_usd": 5, "lora_rank": 32}


def test_errors_carry_code_and_hint(gateway: FakeGateway) -> None:
    with pytest.raises(FeynError) as caught:
        tune.Client()._http.request("POST", "/v1/tune/runs", json={"base_model": "x", "budget_usd": 0})
    assert (caught.value.status, caught.value.code, caught.value.hint) == (400, "invalid_budget", "set it")


def test_wait_ready_polls_until_ready(gateway: FakeGateway) -> None:
    run = tune.Client().create_run("Qwen/Qwen3.5-9B", budget_usd=5)
    assert run.wait_ready().status == "ready"


def test_metrics_pages_through_everything(gateway: FakeGateway) -> None:
    run = tune.Client().create_run("Qwen/Qwen3.5-9B", budget_usd=5)
    assert [event["seq"] for event in run.metrics(limit=2)] == [1, 2, 3, 4, 5]


def test_service_client_needs_no_budget(gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEYN_TUNE_BUDGET_USD", raising=False)
    with tune.ServiceClient(quiet=True) as svc:
        svc.run_for("Qwen/Qwen3.5-9B")
    create = next(r for r in gateway.requests if r.method == "POST" and r.url.path == "/v1/tune/runs")
    assert json.loads(create.content) == {"base_model": "Qwen/Qwen3.5-9B", "lora_rank": 32}


def test_service_client_reuses_run_and_stops_on_close(gateway: FakeGateway) -> None:
    with tune.ServiceClient(budget_usd=5, quiet=True) as svc:
        first = svc.run_for("Qwen/Qwen3.5-9B")
        assert svc.run_for("Qwen/Qwen3.5-9B") is first
        connection = first.connection()
        assert connection is first.connection()
        with pytest.raises(FeynError):
            svc.run_for("Qwen/Qwen3.5-9B", rank=16)
    assert gateway.runs["run_1"]["status"] == "stopped"
    assert len(gateway.runs) == 1


def test_normalize_conversation() -> None:
    assert normalize_conversation([{"role": "user", "content": "hi"}]) is None
    assert normalize_conversation(
        json.dumps(
            [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": "hello"},
            ]
        )
    ) == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert (
        normalize_conversation([{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}])
        is None
    )


def test_load_and_split(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    good = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    lines = [dict(good, repo=f"r{i % 5}") for i in range(50)] + [{"messages": []}]
    path.write_text("\n".join(json.dumps(line) for line in lines))
    rows, skipped = load_conversations(str(path))
    assert (len(rows), skipped) == (50, 1)
    train, held = split_heldout(rows, fraction=0.2, group=lambda row: row["repo"])
    assert {r["repo"] for r in train}.isdisjoint({r["repo"] for r in held})
    assert len(train) + len(held) == 50 and held


def test_log_metrics_posts_events(gateway: FakeGateway) -> None:
    run = tune.Client().create_run("Qwen/Qwen3.5-9B", budget_usd=5)
    assert run.log_metrics([{"event": "train", "step": 1}]) == 1
    assert gateway.pushed == [{"event": "train", "step": 1}]


def test_reporting_logs_locally_and_to_the_run() -> None:
    from feyn.tune.recipes.sft import _reporting

    class FailingRun:
        id = "run_x"
        calls = 0

        def log_metrics(self, events: list[dict[str, Any]]) -> Never:
            self.calls += 1
            raise FeynError(503, "down")

    seen, run = [], FailingRun()
    log = _reporting(seen.append, run)
    log({"event": "train"})
    log({"event": "train"})
    assert run.calls == 2
    assert [e["event"] for e in seen] == ["train", "warning", "train"]


def test_reasoning_detection() -> None:
    from feyn.tune.recipes.sft import _has_reasoning

    plain = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    thinking = {"messages": [{"role": "assistant", "content": "<think>hm</think>a"}]}
    assert not _has_reasoning([plain])
    assert _has_reasoning([plain, thinking])
