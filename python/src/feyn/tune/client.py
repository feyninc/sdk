"""Clients for a run's training server: sessions, futures, training and sampling.

The server speaks the Tinker-compatible HTTP API (`/api/v1/...`). Every call is submitted at once and
returns an `APIFuture`; `.result()` long-polls `retrieve_future`. Calls on one
`TrainingClient` carry increasing `seq_id`s, so the server applies them in submission order:

    conn = Connection(run.training_url, api_key)
    tc = conn.create_lora_training_client("Qwen/Qwen3.5-9B", rank=32)
    fwd = tc.forward_backward(batch, "cross_entropy")
    opt = tc.optim_step(AdamParams(learning_rate=2e-4))
    fwd.result(), opt.result()
"""

import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Generic, TypeVar, cast

import httpx

from feyn._http import FeynError
from feyn._version import __version__
from feyn.tune import _proto
from feyn.tune.types import (
    AdamParams,
    Datum,
    ForwardBackwardOutput,
    ModelInput,
    OptimStepResponse,
    SampleResponse,
    SamplingParams,
    SaveWeightsForSamplerResponse,
    SaveWeightsResponse,
)

T = TypeVar("T")

HEARTBEAT_S = 10
POLL_TIMEOUT_S = 45
RETRYABLE = {429, 502, 503, 504}
MAX_TRANSPORT_RETRIES = 8


def _error(response: httpx.Response) -> FeynError:
    try:
        body = response.json()
    except ValueError:
        body = {"detail": response.text[:500]}
    detail = body.get("detail") if isinstance(body, dict) else None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return FeynError(
            response.status_code, error.get("message") or str(error), error.get("code"), error.get("hint")
        )
    if isinstance(error, str) and isinstance(body.get("message"), str):
        return FeynError(response.status_code, body["message"], error)
    message = detail if isinstance(detail, str) else str(detail or error or response.reason_phrase)
    return FeynError(response.status_code, message, "training_error")


class Connection:
    """One session on a run's training server: HTTP, the session id and its heartbeat."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 60) -> None:
        headers = {"User-Agent": f"feyn-python/{__version__}"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self._lock = threading.Lock()
        self._session_id: str | None = None
        self._stop = threading.Event()
        self._sampling_seq = itertools.count()
        self._model_seq = itertools.count()

    def request(
        self, method: str, path: str, *, timeout: float | None = None, **kwargs: Any
    ) -> httpx.Response:
        """One API call, retried on connection errors and 429/502/503/504."""
        for attempt in range(MAX_TRANSPORT_RETRIES + 1):
            try:
                response = self._http.request(
                    method,
                    path,
                    timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
                    **kwargs,
                )
            except httpx.TimeoutException:
                raise
            except httpx.TransportError as error:
                if attempt == MAX_TRANSPORT_RETRIES:
                    raise FeynError(
                        0, f"Could not reach the training server: {error}", "network_error"
                    ) from error
            else:
                if response.status_code not in RETRYABLE or attempt == MAX_TRANSPORT_RETRIES:
                    return response
            time.sleep(min(30.0, 0.5 * 2**attempt))
        raise AssertionError("unreachable")

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = self.request("POST", f"/api/v1/{path}", json=body)
        if not response.is_success:
            raise _error(response)
        return response.json()

    @property
    def session_id(self) -> str:
        with self._lock:
            if self._session_id is None:
                body = {"tags": [], "sdk_version": f"feyn-{__version__}", "type": "create_session"}
                self._session_id = self.post("create_session", body)["session_id"]
                threading.Thread(target=self._heartbeat, args=(self._session_id,), daemon=True).start()
            return self._session_id

    def _heartbeat(self, session_id: str) -> None:
        body = {"session_id": session_id, "type": "session_heartbeat"}
        while not self._stop.wait(HEARTBEAT_S):
            try:
                self.post("session_heartbeat", body)
            except (FeynError, httpx.HTTPError):
                pass

    def future(self, request_id: str, decode: Callable[[Any], T], proto: bool = False) -> "APIFuture[T]":
        return APIFuture(self, request_id, decode, proto)

    def create_lora_training_client(
        self,
        base_model: str,
        rank: int = 32,
        seed: int | None = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = True,
    ) -> "TrainingClient":
        lora = {
            "rank": rank,
            "seed": seed,
            "train_mlp": train_mlp,
            "train_attn": train_attn,
            "train_unembed": train_unembed,
        }
        body = {
            "session_id": self.session_id,
            "model_seq_id": next(self._model_seq),
            "base_model": base_model,
            "lora_config": lora,
            "model_role": "policy",
        }
        created = self.post("create_model", body)
        self.future(created["request_id"], lambda value: value).result()
        return TrainingClient(self, created["model_id"], base_model, rank)

    def create_sampling_client(
        self, base_model: str | None = None, model_path: str | None = None
    ) -> "SamplingClient":
        """A sampler for the base model, or for saved sampler weights (`feyn://<run_id>/sampler_weights/<name>`)."""
        if (base_model is None) == (model_path is None):
            raise ValueError("pass exactly one of base_model or model_path")
        body = {
            "session_id": self.session_id,
            "sampling_session_seq_id": next(self._sampling_seq),
            "base_model": base_model,
            "model_path": model_path,
            "type": "create_sampling_session",
        }
        return SamplingClient(self, self.post("create_sampling_session", body)["sampling_session_id"])

    def next_sampling_seq(self) -> int:
        return next(self._sampling_seq)

    def close(self) -> None:
        self._stop.set()
        self._http.close()


class APIFuture(Generic[T]):
    """A submitted request. `result()` blocks until the server finishes it."""

    def __init__(self, conn: Connection, request_id: str, decode: Callable[[Any], T], proto: bool) -> None:
        self.request_id = str(request_id)
        self._conn = conn
        self._decode = decode
        self._proto = proto
        self._done = False
        self._value: T | None = None

    def result(self, timeout: float | None = None) -> T:
        if self._done:
            return cast(T, self._value)
        deadline = None if timeout is None else time.monotonic() + timeout
        headers = {"Accept": _proto.CONTENT_TYPE} if self._proto else {}
        while True:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"request {self.request_id} not done after {timeout} s")
            try:
                response = self._conn.request(
                    "POST",
                    "/api/v1/retrieve_future",
                    json={"request_id": self.request_id},
                    headers=headers,
                    timeout=POLL_TIMEOUT_S,
                )
            except httpx.TimeoutException:
                continue
            if response.status_code == 408:
                continue
            if not response.is_success:
                raise _error(response)
            if _proto.CONTENT_TYPE in response.headers.get("content-type", ""):
                value: Any = response.content
            else:
                value = response.json()
                if isinstance(value, dict) and value.get("type") == "try_again":
                    time.sleep(1)
                    continue
                if isinstance(value, dict) and "error" in value:
                    raise FeynError(400, str(value["error"]), "training_error")
            self._value, self._done = self._decode(value), True
            return self._value

    def done(self) -> bool:
        return self._done


def _fb_output(value: Any) -> ForwardBackwardOutput:
    if isinstance(value, bytes):
        return _proto.decode_forward_backward_output(value)
    from feyn.tune.types import TensorData

    return ForwardBackwardOutput(
        value.get("loss_fn_output_type", "ArrayRecord"),
        [
            {k: TensorData(v["data"], v.get("dtype", "float32"), v.get("shape")) for k, v in item.items()}
            for item in value["loss_fn_outputs"]
        ],
        value.get("metrics", {}),
    )


def _sample_output(value: Any) -> SampleResponse:
    if isinstance(value, bytes):
        return _proto.decode_sample_response(value)
    from feyn.tune.types import SampledSequence

    return SampleResponse(
        [SampledSequence(s["stop_reason"], s["tokens"], s.get("logprobs")) for s in value["sequences"]],
        value.get("prompt_logprobs"),
    )


class TrainingClient:
    """A LoRA adapter being trained on the server (Tinker's `TrainingClient`)."""

    def __init__(self, conn: Connection, model_id: str, base_model: str, rank: int) -> None:
        self.connection = conn
        self.model_id = model_id
        self.base_model = base_model
        self.rank = rank
        self._seq = itertools.count(1)

    def _submit(self, path: str, body: dict[str, Any], decode: Callable[[Any], T]) -> APIFuture[T]:
        created = self.connection.post(path, {"model_id": self.model_id, "seq_id": next(self._seq), **body})
        return self.connection.future(created["request_id"], decode)

    def _forward(
        self, data: list[Datum], loss_fn: str, loss_fn_config: dict[str, Any] | None, forward_only: bool
    ) -> APIFuture[ForwardBackwardOutput]:
        if not data:
            raise ValueError("no data")
        body = _proto.encode_forward_backward(
            self.model_id, data, loss_fn, loss_fn_config, next(self._seq), forward_only
        )
        response = self.connection.request(
            "POST",
            "/api/v1/forward_backward",
            content=body,
            headers={"Content-Type": _proto.CONTENT_TYPE},
        )
        if not response.is_success:
            raise _error(response)
        return self.connection.future(response.json()["request_id"], _fb_output, proto=True)

    def forward_backward(
        self, data: list[Datum], loss_fn: str = "cross_entropy", loss_fn_config: dict[str, Any] | None = None
    ) -> APIFuture[ForwardBackwardOutput]:
        """Compute the loss on `data` and accumulate its gradients."""
        return self._forward(data, loss_fn, loss_fn_config, False)

    def forward(
        self, data: list[Datum], loss_fn: str = "cross_entropy", loss_fn_config: dict[str, Any] | None = None
    ) -> APIFuture[ForwardBackwardOutput]:
        """The loss and per-token logprobs on `data`, without gradients."""
        return self._forward(data, loss_fn, loss_fn_config, True)

    def optim_step(self, adam_params: AdamParams) -> APIFuture[OptimStepResponse]:
        """Apply the accumulated gradients."""
        return self._submit(
            "optim_step",
            {"adam_params": asdict(adam_params)},
            lambda value: OptimStepResponse(value.get("metrics")),
        )

    def save_state(self, name: str) -> APIFuture[SaveWeightsResponse]:
        """Save adapter and optimizer state, for `load_state` later."""
        return self._submit(
            "save_weights",
            {"path": name, "type": "save_weights"},
            lambda value: SaveWeightsResponse(value["path"]),
        )

    def load_state(self, path: str, optimizer: bool = True) -> APIFuture[None]:
        return self._submit(
            "load_weights", {"path": path, "optimizer": optimizer, "type": "load_weights"}, lambda _: None
        )

    def load_state_with_optimizer(self, path: str) -> APIFuture[None]:
        return self.load_state(path, optimizer=True)

    def save_weights_for_sampler(self, name: str) -> APIFuture[SaveWeightsForSamplerResponse]:
        """Save the adapter for sampling; the result's `path` is `feyn://<run_id>/sampler_weights/<name>`."""
        return self._submit(
            "save_weights_for_sampler",
            {"path": name, "type": "save_weights_for_sampler"},
            lambda value: SaveWeightsForSamplerResponse(value.get("path"), value.get("sampling_session_id")),
        )

    def save_weights_and_get_sampling_client(self, name: str | None = None) -> "SamplingClient":
        """A sampler for the adapter as it is now."""
        if name is not None:
            path = self.save_weights_for_sampler(name).result().path
            return self.connection.create_sampling_client(model_path=path)
        saved = self._submit(
            "save_weights_for_sampler",
            {
                "sampling_session_seq_id": self.connection.next_sampling_seq(),
                "type": "save_weights_for_sampler",
            },
            lambda value: SaveWeightsForSamplerResponse(value.get("path"), value.get("sampling_session_id")),
        ).result()
        if not saved.sampling_session_id:
            raise FeynError(500, "the server did not return a sampling session", "training_error")
        return SamplingClient(self.connection, saved.sampling_session_id)

    def create_sampling_client(self, model_path: str) -> "SamplingClient":
        return self.connection.create_sampling_client(model_path=model_path)

    def get_info(self) -> dict[str, Any]:
        return self.connection.post("get_info", {"model_id": self.model_id})

    def get_tokenizer(self) -> Any:
        from feyn.tune.recipes.renderers import get_tokenizer

        return get_tokenizer(self.base_model)


class SamplingClient:
    """Generates from the base model or a saved adapter (Tinker's `SamplingClient`)."""

    def __init__(self, conn: Connection, sampling_session_id: str) -> None:
        self.connection = conn
        self.sampling_session_id = sampling_session_id
        self._seq = itertools.count()

    def sample(
        self,
        prompt: ModelInput,
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
    ) -> APIFuture[SampleResponse]:
        body = {
            "sampling_session_id": self.sampling_session_id,
            "seq_id": next(self._seq),
            "num_samples": num_samples,
            "prompt": prompt.to_json(),
            "sampling_params": asdict(sampling_params or SamplingParams()),
            "prompt_logprobs": include_prompt_logprobs,
            "topk_prompt_logprobs": topk_prompt_logprobs,
            "type": "sample",
        }
        created = self.connection.post("asample", body)
        return self.connection.future(created["request_id"], _sample_output, proto=True)

    def compute_logprobs(self, prompt: ModelInput) -> APIFuture[list[float | None]]:
        """Logprob of every prompt token under the model (the first is None)."""
        future = self.sample(prompt, 1, SamplingParams(max_tokens=1), include_prompt_logprobs=True)
        return _Mapped(future, lambda response: response.prompt_logprobs or [])


class _Mapped(APIFuture[T]):
    def __init__(self, inner: APIFuture[Any], fn: Callable[[Any], T]) -> None:
        self._inner, self._fn = inner, fn
        self.request_id = inner.request_id

    def result(self, timeout: float | None = None) -> T:
        return self._fn(self._inner.result(timeout))

    def done(self) -> bool:
        return self._inner.done()


TinkerConnection = Connection  # feyn-sdk 0.1.0 name
