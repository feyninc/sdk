import os
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from types import TracebackType
from typing import Any, Self

from feyn._http import FeynError, HTTPClient

Message = Mapping[str, Any]
Scalar = str | int | float | bool
BATCH_MAX_ITEMS = 5_000


def _millis(value: datetime | float | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return int(value.timestamp() * 1000)
    return int(value * 1000)


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    raise TypeError(f"expected a message dict, got {type(value).__name__}")


def trace_body(
    trace_key: str,
    messages: Iterable[Message | Any],
    *,
    started_at: datetime | float,
    completed_at: datetime | float | None = None,
    model: str | None = None,
    output: str | None = None,
    reasoning: str | None = None,
    cost_usd: float | None = None,
    latency_ms: float | None = None,
    status: int | None = None,
    metadata: Mapping[str, Scalar] | None = None,
) -> dict[str, Any]:
    """The `POST /v1/traces` body. Times are datetimes or Unix seconds."""
    body: dict[str, Any] = {
        "traceKey": trace_key,
        "messages": [_as_dict(message) for message in messages],
        "startedAt": _millis(started_at),
        "completedAt": _millis(completed_at),
        "modelKey": model,
        "output": output,
        "reasoning": reasoning,
        "cost": cost_usd,
        "latency": latency_ms,
        "status": status,
        "metadata": dict(metadata) if metadata else None,
    }
    return {name: value for name, value in body.items() if value is not None}


def _batch_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    fields = dict(trace)
    trace_key: str = fields.pop("trace_key")
    messages: Iterable[Message | Any] = fields.pop("messages")
    started_at: datetime | float = fields.pop("started_at", None) or time.time()
    return trace_body(trace_key, messages, started_at=started_at, **fields)


class Client:
    """Writes traces and scores to one project (`project=` or `FEYN_PROJECT`)."""

    def __init__(
        self,
        project: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30,
    ) -> None:
        project = project or os.environ.get("FEYN_PROJECT")
        if not project:
            raise FeynError(
                400,
                "No Feyn project.",
                "missing_project",
                "Pass project= or set FEYN_PROJECT to a project key.",
            )
        self.project = project
        self.http = HTTPClient(api_key, base_url, timeout=timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.http.close()

    def _post(self, path: str, body: Mapping[str, Any], method: str = "POST") -> Any:
        return self.http.request(method, path, json=body, headers={"X-Feyn-Project": self.project})

    def write(
        self,
        trace_key: str,
        messages: Iterable[Message | Any],
        *,
        started_at: datetime | float | None = None,
        completed_at: datetime | float | None = None,
        model: str | None = None,
        output: str | None = None,
        reasoning: str | None = None,
        cost_usd: float | None = None,
        latency_ms: float | None = None,
        status: int | None = None,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> str:
        """Writes one trace and returns its `trace_key`. Writing the same key again updates it.

        `messages` is the whole conversation, request plus completion, in OpenAI's shape
        (dicts or OpenAI SDK message objects). Times are datetimes or Unix seconds;
        `started_at` defaults to now. `model` must be a model key on the project, or None.
        """
        body = trace_body(
            trace_key,
            messages,
            started_at=started_at if started_at is not None else time.time(),
            completed_at=completed_at,
            model=model,
            output=output,
            reasoning=reasoning,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            status=status,
            metadata=metadata,
        )
        return self._post("/v1/traces", body)["id"]

    def score(self, trace_key: str, name: str, value: Scalar) -> None:
        """Sets score `name` on a trace. The name must be defined on the project."""
        self._post("/v1/scores", {"traceKey": trace_key, "name": name, "value": value})

    def delete_score(self, trace_key: str, name: str) -> None:
        """Removes score `name` from a trace. Missing scores are ignored."""
        self._post("/v1/scores", {"traceKey": trace_key, "name": name}, method="DELETE")

    def write_batch(
        self,
        traces: Sequence[Mapping[str, Any]] = (),
        scores: Sequence[tuple[str, str, Scalar]] = (),
    ) -> dict[str, int]:
        """Writes many traces and scores, 5,000 items per request, and returns the counts.

        Each trace is a dict of `write`'s keyword arguments plus `trace_key` and `messages`.
        Each score is `(trace_key, name, value)`. One invalid item rejects its request.
        """
        trace_bodies = [_batch_trace(trace) for trace in traces]
        score_bodies = [{"traceKey": key, "name": name, "value": value} for key, name, value in scores]
        items: list[tuple[str, dict[str, Any]]] = [("traces", body) for body in trace_bodies] + [
            ("scores", body) for body in score_bodies
        ]
        written = {"traces": 0, "scores": 0}
        for start in range(0, len(items), BATCH_MAX_ITEMS):
            chunk = items[start : start + BATCH_MAX_ITEMS]
            result = self._post(
                "/v1/traces/batch",
                {
                    "traces": [body for kind, body in chunk if kind == "traces"],
                    "scores": [body for kind, body in chunk if kind == "scores"],
                },
            )
            written["traces"] += result["traces"]
            written["scores"] += result["scores"]
        return written

    def start(
        self,
        trace_key: str,
        messages: Iterable[Message | Any],
        *,
        model: str | None = None,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> "Trace":
        """A context manager that times one model call and writes its trace on exit."""
        return Trace(self, trace_key, messages, model=model, metadata=metadata)


class Trace:
    """One model call being traced. Call `complete()` with the response before the block ends.

    On exit the trace is written with its latency. If the block raises, the trace is
    still written, with the error's HTTP status when it has one, and the error propagates.
    """

    def __init__(
        self,
        client: Client,
        trace_key: str,
        messages: Iterable[Message | Any],
        *,
        model: str | None = None,
        metadata: Mapping[str, Scalar] | None = None,
    ) -> None:
        self.client = client
        self.trace_key = trace_key
        self.messages = [_as_dict(message) for message in messages]
        self.model = model
        self.metadata = dict(metadata) if metadata else None
        self.output: str | None = None
        self.reasoning: str | None = None
        self.cost_usd: float | None = None
        self.status: int | None = None
        self._started = 0.0
        self._clock = 0.0

    def __enter__(self) -> Self:
        self._started = time.time()
        self._clock = time.perf_counter()
        return self

    def complete(
        self,
        response: Any = None,
        *,
        output: str | None = None,
        messages: Iterable[Message | Any] = (),
        cost_usd: float | None = None,
        status: int = 200,
    ) -> None:
        """Records the result.

        `response` may be an OpenAI chat completion (object or dict); its first choice's
        message is appended and its text and reasoning are taken from it. Otherwise pass
        `output` and the new `messages` yourself.
        """
        if response is not None:
            data = _as_dict(response)
            message = dict(data["choices"][0]["message"])
            self.messages.append({key: value for key, value in message.items() if value is not None})
            output = output if output is not None else message.get("content")
            self.reasoning = message.get("reasoning") or message.get("reasoning_content")
        self.messages.extend(_as_dict(message) for message in messages)
        if output is not None:
            self.output = output
        if cost_usd is not None:
            self.cost_usd = cost_usd
        self.status = status

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
    ) -> None:
        latency_ms = (time.perf_counter() - self._clock) * 1000
        status = self.status
        if error is not None:
            code = getattr(error, "status_code", None) or getattr(error, "status", None)
            status = code if isinstance(code, int) and code > 0 else None
        self.client.write(
            self.trace_key,
            self.messages,
            started_at=self._started,
            completed_at=self._started + latency_ms / 1000,
            model=self.model,
            output=self.output,
            reasoning=self.reasoning,
            cost_usd=self.cost_usd,
            latency_ms=round(latency_ms, 3),
            status=status,
            metadata=self.metadata,
        )
