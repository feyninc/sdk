"""Tinker-compatible data types: what goes into and comes out of a training server."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

StopReason = Literal["stop", "length"]


@dataclass
class EncodedTextChunk:
    tokens: list[int]
    type: Literal["encoded_text"] = "encoded_text"

    @property
    def length(self) -> int:
        return len(self.tokens)

    def to_json(self) -> dict[str, Any]:
        return {"type": self.type, "tokens": list(self.tokens)}


@dataclass
class ModelInput:
    """A token sequence, held as chunks so renderers can keep message boundaries."""

    chunks: list[EncodedTextChunk] = field(default_factory=list)

    @classmethod
    def from_ints(cls, tokens: list[int]) -> "ModelInput":
        return cls([EncodedTextChunk(list(tokens))])

    @classmethod
    def empty(cls) -> "ModelInput":
        return cls()

    def to_ints(self) -> list[int]:
        return [token for chunk in self.chunks for token in chunk.tokens]

    @property
    def length(self) -> int:
        return sum(chunk.length for chunk in self.chunks)

    def append(self, chunk: EncodedTextChunk) -> "ModelInput":
        return ModelInput([*self.chunks, chunk])

    def append_int(self, token: int) -> "ModelInput":
        return self.append(EncodedTextChunk([token]))

    def to_json(self) -> dict[str, Any]:
        return {"chunks": [chunk.to_json() for chunk in self.chunks]}


TensorDtype = Literal["int64", "float32"]


@dataclass
class TensorData:
    data: list[int] | list[float]
    dtype: TensorDtype = "float32"
    shape: list[int] | None = None

    @classmethod
    def from_list(cls, values: list[int] | list[float]) -> "TensorData":
        values = list(values)
        dtype: TensorDtype = "int64" if all(isinstance(v, int) for v in values) and values else "float32"
        return cls(values, dtype, [len(values)])

    def tolist(self) -> list[int] | list[float]:
        return list(self.data)


@dataclass(init=False)
class Datum:
    """One training example. For cross-entropy, `loss_fn_inputs` holds `target_tokens`
    (int64, the next token at every input position) and `weights` (float32)."""

    model_input: ModelInput
    loss_fn_inputs: dict[str, TensorData]

    def __init__(
        self, model_input: ModelInput, loss_fn_inputs: Mapping[str, TensorData | list[int] | list[float]]
    ) -> None:
        self.model_input = model_input
        self.loss_fn_inputs = {
            name: value if isinstance(value, TensorData) else TensorData.from_list(value)
            for name, value in loss_fn_inputs.items()
        }


@dataclass
class AdamParams:
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


@dataclass
class SamplingParams:
    max_tokens: int | None = None
    seed: int | None = None
    stop: list[int] | list[str] | None = None
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0


@dataclass
class ForwardBackwardOutput:
    """Per-datum outputs (`logprobs` for cross-entropy) and the loss function's metrics."""

    loss_fn_output_type: str
    loss_fn_outputs: list[dict[str, TensorData]]
    metrics: dict[str, float]


@dataclass
class OptimStepResponse:
    metrics: dict[str, float] | None = None


@dataclass
class SaveWeightsResponse:
    path: str


@dataclass
class SaveWeightsForSamplerResponse:
    path: str | None
    sampling_session_id: str | None = None


@dataclass
class SampledSequence:
    stop_reason: StopReason
    tokens: list[int]
    logprobs: list[float] | None = None


@dataclass
class SampleResponse:
    sequences: list[SampledSequence]
    prompt_logprobs: list[float | None] | None = None
    prompt_cache_hit_tokens: int = 0
