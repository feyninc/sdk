import hashlib
import json
import sys

import httpx
import pytest

from feyn.cli import main

RUN = {
    "id": "run_1",
    "status": "ready",
    "base_model": "Qwen/Qwen3.5-9B",
    "lora_rank": 32,
    "spend_usd": 1.8624,
    "created_at": 1796150000.0,
    "stop_reason": None,
}


CHECKPOINT = {
    "id": "sampler_weights/final",
    "run_id": "run_1",
    "kind": "adapter",
    "status": "ready",
    "size_bytes": 116425592,
    "created_at": 1796150000.0,
}
ADAPTER = b"bytes"
ADAPTER_SHA = hashlib.sha256(ADAPTER).hexdigest()


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if request.url.host == "r2.example":
        assert "authorization" not in request.headers
        return httpx.Response(200, content=ADAPTER)
    if request.headers.get("authorization") != "Bearer fn_test":
        return httpx.Response(
            401, json={"error": {"message": "invalid API key", "code": "invalid_api_key", "hint": "check it"}}
        )
    if path == "/v1/tune/models":
        rates = {"train": 1.29, "prompt": 0.27, "cached_prompt": 0.054, "sample": 0.79}
        return httpx.Response(
            200,
            json={
                "models": [{"name": "Qwen/Qwen3.5-9B", "max_length": 16384, "usd_per_million_tokens": rates}]
            },
        )
    if path == "/v1/tune/estimate":
        body = json.loads(request.content)
        return httpx.Response(200, json={"model": {}, "tokens": body, "estimated_usd": 2.58})
    if path == "/v1/tune/runs" and request.method == "GET":
        return httpx.Response(200, json={"runs": [RUN], "next_cursor": "c2"})
    if path == "/v1/tune/runs" and request.method == "POST":
        return httpx.Response(201, json={**RUN, **json.loads(request.content)})
    if path == "/v1/tune/runs/run_1/stop":
        return httpx.Response(200, json={**RUN, "status": "stopped"})
    if path == "/v1/tune/runs/run_1/metrics":
        items = [{"seq": 1, "event": "train", "loss": 0.9}, {"seq": 2, "event": "eval", "heldout_nll": 0.43}]
        return httpx.Response(200, json={"items": items, "next": None})
    if path == "/v1/tune/runs/run_1":
        return httpx.Response(200, json=RUN)
    if path in ("/v1/tune/runs/run_1/checkpoints", "/v1/tune/checkpoints"):
        return httpx.Response(200, json={"checkpoints": [CHECKPOINT]})
    if path == "/v1/tune/runs/run_1/checkpoints/sampler_weights/final/download":
        files = [
            {
                "name": "adapter_model.safetensors",
                "size_bytes": 5,
                "sha256": ADAPTER_SHA,
                "url": "https://r2.example/a?sig=1",
            }
        ]
        return httpx.Response(200, json={"checkpoint": CHECKPOINT, "expires_at": 1, "files": files})
    return httpx.Response(404, json={"error": {"message": "run not found", "code": "not_found"}})


@pytest.fixture
def api(monkeypatch):
    requests: list[httpx.Request] = []
    monkeypatch.setenv("FEYN_API_KEY", "fn_test")
    monkeypatch.setenv("FEYN_BASE_URL", "https://api.example")
    original = httpx.Client.__init__

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    def init(self, *args, **kwargs):
        original(self, *args, transport=httpx.MockTransport(record), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    return requests


def test_runs_ls_prints_a_table_and_next_page(api, capsys):
    assert main(["tune", "runs", "ls"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["ID", "MODEL", "STATUS", "SPEND", "CREATED"]
    assert lines[1].split()[:4] == ["run_1", "Qwen/Qwen3.5-9B", "ready", "$1.86"]
    assert lines[-1] == "More: feyn tune runs ls --cursor c2"


def test_runs_get_json_is_the_raw_response(api, capsys):
    assert main(["tune", "runs", "get", "run_1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == RUN


def test_runs_get_hides_empty_fields(api, capsys):
    main(["tune", "runs", "get", "run_1"])
    out = capsys.readouterr().out
    assert "spend_usd" in out and "stop_reason" not in out


def test_runs_create_sends_only_what_was_set(api, capsys):
    assert main(["tune", "runs", "create", "Qwen/Qwen3.5-9B", "--idempotency-key", "k1", "--json"]) == 0
    create = api[-1]
    assert create.headers["idempotency-key"] == "k1"
    assert json.loads(create.content) == {"base_model": "Qwen/Qwen3.5-9B", "lora_rank": 32}


def test_runs_create_with_budget_and_timeouts(api, capsys):
    main(
        [
            "tune",
            "runs",
            "create",
            "Qwen/Qwen3.5-9B",
            "--budget",
            "5",
            "--idle-timeout",
            "300",
            "--rank",
            "16",
        ]
    )
    assert json.loads(api[-1].content) == {
        "base_model": "Qwen/Qwen3.5-9B",
        "lora_rank": 16,
        "budget_usd": 5.0,
        "idle_timeout_s": 300,
    }


def test_runs_stop(api, capsys):
    assert main(["tune", "runs", "stop", "run_1"]) == 0
    assert capsys.readouterr().out.strip() == "run_1  stopped"


def test_runs_metrics_filters_by_event(api, capsys):
    main(["tune", "runs", "metrics", "run_1", "--event", "eval", "--json"])
    assert json.loads(capsys.readouterr().out) == [{"seq": 2, "event": "eval", "heldout_nll": 0.43}]


def test_models_ls_shows_prices(api, capsys):
    main(["tune", "models", "ls"])
    row = capsys.readouterr().out.splitlines()[1].split()
    assert row == ["Qwen/Qwen3.5-9B", "16384", "1.29", "0.27", "0.054", "0.79"]


def test_estimate_sends_token_counts(api, capsys):
    main(["tune", "estimate", "Qwen/Qwen3.5-9B", "--train-tokens", "2000000", "--json"])
    assert json.loads(api[-1].content) == {"base_model": "Qwen/Qwen3.5-9B", "train_tokens": 2000000}
    assert json.loads(capsys.readouterr().out)["estimated_usd"] == 2.58


def test_api_errors_exit_1_with_the_hint(api, capsys):
    assert main(["tune", "runs", "get", "run_404"]) == 1
    assert capsys.readouterr().err.strip() == "error: run not found"


def test_api_errors_as_json(api, capsys):
    assert main(["tune", "runs", "ls", "--api-key", "fn_wrong", "--json"]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["status"], error["code"], error["hint"]) == (401, "invalid_api_key", "check it")


def test_missing_api_key(api, monkeypatch, capsys):
    monkeypatch.delenv("FEYN_API_KEY")
    assert main(["tune", "runs", "ls"]) == 1
    assert "FEYN_API_KEY" in capsys.readouterr().err


def test_unknown_command_exits_2():
    with pytest.raises(SystemExit) as caught:
        main(["tune", "jobs"])
    assert caught.value.code == 2


def test_runs_create_sends_the_project(api, capsys):
    assert main(["tune", "runs", "create", "Qwen/Qwen3.5-9B", "--project", "evals", "--json"]) == 0
    assert json.loads(api[-1].content)["project"] == "evals"
    assert main(["tune", "runs", "ls", "--project", "evals"]) == 0
    assert api[-1].url.params["project"] == "evals"


def test_checkpoints_ls_and_download(api, capsys, tmp_path):
    assert main(["tune", "checkpoints", "ls", "--run", "run_1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["ID", "RUN", "KIND", "STATUS", "SIZE", "SAVED"]
    assert lines[1].split()[:6] == ["sampler_weights/final", "run_1", "adapter", "ready", "116.4", "MB"]
    assert (
        main(["tune", "checkpoints", "download", "run_1", "sampler_weights/final", "-o", str(tmp_path)]) == 0
    )
    assert (tmp_path / "adapter_model.safetensors").read_bytes() == ADAPTER


def test_download_rejects_a_bad_checksum(api, monkeypatch, tmp_path):
    monkeypatch.setattr(sys.modules[__name__], "ADAPTER", b"tampered")
    assert (
        main(["tune", "checkpoints", "download", "run_1", "sampler_weights/final", "-o", str(tmp_path)]) == 1
    )
    assert not (tmp_path / "adapter_model.safetensors").exists()
