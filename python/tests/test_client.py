import json
import struct
from typing import Any

import httpx
import pytest

from feyn import FeynError
from feyn.tune import _proto
from feyn.tune.client import Connection
from feyn.tune.types import AdamParams, Datum, ModelInput, SamplingParams


def _fb_output(logprobs: list[list[float]]) -> bytes:
    data = b"".join(struct.pack(f"<{len(lp)}f", *lp) for lp in logprobs)
    offsets, total = [0], 0
    for lp in logprobs:
        total += 4 * len(lp)
        offsets.append(total)
    tensor = (
        _proto._len_field(1, data)
        + _proto._len_field(2, struct.pack(f"<{len(offsets)}q", *offsets))
        + _proto._int_field(3, _proto.DTYPE_FLOAT32)
    )
    record = _proto._len_field(2, _proto._str_field(1, "logprobs") + _proto._len_field(2, tensor))
    record += _proto._int_field(3, len(logprobs))
    metric = _proto._str_field(1, "loss:sum") + _proto._double_field(2, 1.5)
    return _proto._str_field(1, "ArrayRecord") + _proto._len_field(2, record) + _proto._len_field(3, metric)


def _sample_output(tokens: list[int]) -> bytes:
    seq = _proto._int_field(1, 1) + _proto._len_field(2, struct.pack(f"<{len(tokens)}i", *tokens))
    return _proto._len_field(1, seq)


class FakeBox:
    """The Tinker endpoints of a training server, enough for one SFT step and a sample."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.futures: dict[str, object] = {}
        self.timeouts_left = 1

    def _future(self, value: object) -> dict[str, str]:
        request_id = str(len(self.futures) + 1)
        self.futures[request_id] = value
        return {"request_id": request_id, "future_id": request_id, "status": "pending"}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/v1/tune/runs/run_1/api/v1/")
        assert request.headers["authorization"] == "Bearer fn_test"
        if path == "forward_backward":
            assert request.headers["content-type"] == _proto.CONTENT_TYPE
            body: Any = request.content
        else:
            body = json.loads(request.content)
        self.calls.append((path, body))
        if path == "create_session":
            return httpx.Response(200, json={"session_id": "session_1"})
        if path == "create_model":
            return httpx.Response(200, json={"model_id": "model_1", **self._future({"model_id": "model_1"})})
        if path == "forward_backward":
            return httpx.Response(200, json=self._future(_fb_output([[-0.5, -1.0], [-2.0]])))
        if path == "optim_step":
            return httpx.Response(200, json=self._future({"metrics": {"lr": 1e-4}}))
        if path == "save_weights_for_sampler":
            return httpx.Response(
                200, json=self._future({"path": None, "type": "x", "sampling_session_id": "s_1"})
            )
        if path == "asample":
            return httpx.Response(200, json=self._future(_sample_output([7, 8, 9])))
        if path == "retrieve_future":
            if self.timeouts_left:
                self.timeouts_left -= 1
                return httpx.Response(408, json={"detail": "Timeout waiting for result"})
            value = self.futures[body["request_id"]]
            if value == "fail":
                return httpx.Response(400, json={"detail": "bad batch"})
            if isinstance(value, bytes):
                assert request.headers["accept"] == _proto.CONTENT_TYPE
                return httpx.Response(200, content=value, headers={"content-type": _proto.CONTENT_TYPE})
            return httpx.Response(200, json=value)
        return httpx.Response(404, json={"detail": "not found"})


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch) -> "FakeBox":
    fake = FakeBox()
    original = httpx.Client.__init__

    def init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, transport=httpx.MockTransport(fake), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    monkeypatch.setattr("feyn.tune.client.HEARTBEAT_S", 3600)
    return fake


def datum(tokens: list[int]) -> Datum:
    return Datum(
        ModelInput.from_ints(tokens[:-1]),
        {"target_tokens": tokens[1:], "weights": [1.0] * (len(tokens) - 1)},
    )


def test_sft_step_and_sample(box: FakeBox) -> None:
    conn = Connection("https://api.example/v1/tune/runs/run_1", "fn_test")
    tc = conn.create_lora_training_client("Qwen/Qwen3.5-9B", rank=32)
    fwd = tc.forward_backward([datum([1, 2, 3]), datum([4, 5])])
    opt = tc.optim_step(AdamParams(learning_rate=1e-4))
    out = fwd.result()
    assert [o["logprobs"].data for o in out.loss_fn_outputs] == [[-0.5, -1.0], [-2.0]]
    assert out.metrics == {"loss:sum": 1.5}
    assert opt.result().metrics == {"lr": 1e-4}
    sampler = tc.save_weights_and_get_sampling_client()
    sampled = sampler.sample(ModelInput.from_ints([1]), 1, SamplingParams(max_tokens=3)).result()
    assert sampled.sequences[0].tokens == [7, 8, 9] and sampled.sequences[0].stop_reason == "length"

    calls = dict(box.calls)
    assert calls["create_model"]["lora_config"]["rank"] == 32
    assert calls["create_model"]["session_id"] == "session_1"
    assert calls["create_model"]["model_seq_id"] == 0
    seq_ids = [
        body["seq_id"] for path, body in box.calls if path in ("optim_step", "save_weights_for_sampler")
    ]
    assert seq_ids == [2, 3]
    assert calls["asample"]["sampling_session_id"] == "s_1"
    assert calls["asample"]["prompt"] == {"chunks": [{"type": "encoded_text", "tokens": [1]}]}


def test_failed_future_raises(box: FakeBox) -> None:
    conn = Connection("https://api.example/v1/tune/runs/run_1", "fn_test")
    box.timeouts_left = 0
    box.futures["9"] = "fail"
    with pytest.raises(FeynError, match="bad batch"):
        conn.future("9", lambda value: value).result()


def test_tinker_connection_alias() -> None:
    import feyn.tune

    assert feyn.tune.TinkerConnection is feyn.tune.Connection
    assert "TinkerConnection" not in feyn.tune.__all__
