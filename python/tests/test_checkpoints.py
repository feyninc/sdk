import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from feyn import FeynError, tune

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
def api(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    monkeypatch.setenv("FEYN_API_KEY", "fn_test")
    monkeypatch.setenv("FEYN_BASE_URL", "https://api.example")
    original = httpx.Client.__init__

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    def init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, transport=httpx.MockTransport(record), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    return requests


def test_list_and_download_a_checkpoint(api: list[httpx.Request], tmp_path: Path) -> None:
    client = tune.Client()
    assert client.list_checkpoints(run_id="run_1") == [CHECKPOINT]
    assert api[-1].url.path == "/v1/tune/runs/run_1/checkpoints"
    assert client.list_checkpoints(project="evals") == [CHECKPOINT]
    assert api[-1].url.params["project"] == "evals"
    paths = client.download_checkpoint("run_1", "sampler_weights/final", tmp_path)
    assert paths == [tmp_path / "adapter_model.safetensors"]
    assert paths[0].read_bytes() == ADAPTER


def test_download_rejects_a_bad_checksum(
    api: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "ADAPTER", b"tampered")
    with pytest.raises(FeynError) as caught:
        tune.Client().download_checkpoint("run_1", "sampler_weights/final", tmp_path)
    assert caught.value.message == "adapter_model.safetensors failed its checksum"
    assert not (tmp_path / "adapter_model.safetensors").exists()
