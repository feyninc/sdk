"""Supervised building blocks: conversation to `Datum`, mean NLL, recommended LR."""

from collections.abc import Sequence
from typing import Literal

from feyn.tune.recipes.renderers import Message, Qwen3_5Renderer, TrainOnWhat
from feyn.tune.types import Datum, EncodedTextChunk, ImageChunk, ModelInput, ModelInputChunk, TensorData

# Hidden sizes for the LR rule; Qwen3.5 configs nest them under text_config.
HIDDEN_SIZES = {
    "Qwen/Qwen3.5-2B": 2048,
    "Qwen/Qwen3.5-4B": 2560,
    "Qwen/Qwen3.5-9B": 4096,
    "Qwen/Qwen3.5-27B": 5120,
    "Qwen/Qwen3.5-35B-A3B": 2048,
    "Qwen/Qwen3.6-35B-A3B": 2048,
    "Qwen/Qwen3.8-27B": 5120,
}


def datum_from_model_input_weights(
    model_input: ModelInput,
    weights: Sequence[float],
    max_length: int | None = None,
    reduction: Literal["none", "mean"] = "none",
) -> Datum:
    """Next-token targets: input `tokens[:-1]`, `target_tokens` `tokens[1:]`, weights
    shifted to match. `reduction="mean"` scales an example's weights to sum to 1.

    Image chunks stay in the input with zero weight; one cut by `max_length` is dropped
    with everything after it, and so are images at the end."""
    chunks = _truncate(model_input.chunks, max_length)
    while chunks and isinstance(chunks[-1], ImageChunk):
        chunks.pop()
    tokens = [token for chunk in chunks for token in _target_ids(chunk)]
    targets = tokens[1:]
    images = [isinstance(chunk, ImageChunk) for chunk in chunks for _ in range(chunk.length)]
    shifted = [
        0.0 if image else float(w) for w, image in zip(weights[1 : len(tokens)], images[1:], strict=True)
    ]
    if reduction == "mean":
        total = sum(shifted)
        if total > 0:
            shifted = [w / total for w in shifted]
    elif reduction != "none":
        raise ValueError(f"unknown reduction {reduction!r}")
    if any(isinstance(chunk, ImageChunk) for chunk in chunks):
        last = chunks[-1]
        if not isinstance(last, EncodedTextChunk):
            raise ValueError("a training example with images must end with text")
        inputs = ModelInput([*chunks[:-1], EncodedTextChunk(last.tokens[:-1])])
    else:
        inputs = ModelInput.from_ints(tokens[:-1])
    return Datum(
        inputs,
        {
            "weights": TensorData(shifted, "float32", [len(shifted)]),
            "target_tokens": TensorData(targets, "int64", [len(targets)]),
        },
    )


def _truncate(chunks: list[ModelInputChunk], max_length: int | None) -> list[ModelInputChunk]:
    if max_length is None:
        return list(chunks)
    kept: list[ModelInputChunk] = []
    room = max_length
    for chunk in chunks:
        if chunk.length <= room:
            kept.append(chunk)
            room -= chunk.length
            continue
        if isinstance(chunk, EncodedTextChunk) and room:
            kept.append(EncodedTextChunk(chunk.tokens[:room]))
        break
    return kept


def _target_ids(chunk: ModelInputChunk) -> list[int]:
    return chunk.tokens if isinstance(chunk, EncodedTextChunk) else [0] * chunk.length


def conversation_to_datum(
    messages: list[Message],
    renderer: Qwen3_5Renderer,
    max_length: int | None = None,
    train_on_what: TrainOnWhat = TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    reduction: Literal["none", "mean"] = "mean",
) -> Datum:
    model_input, weights = renderer.build_supervised_example(messages, train_on_what)
    return datum_from_model_input_weights(model_input, weights, max_length, reduction)


def _values(item: TensorData | Sequence[float]) -> Sequence[float]:
    return item.data if isinstance(item, TensorData) else item


def compute_mean_nll(
    logprobs_list: Sequence[TensorData | Sequence[float]],
    weights_list: Sequence[TensorData | Sequence[float]],
) -> float:
    """`-sum(logprobs * weights) / sum(weights)` over the batch; nan with no weight."""
    weighted = total = 0.0
    for logprobs, weights in zip(logprobs_list, weights_list, strict=True):
        lp, w = _values(logprobs), _values(weights)
        weighted += sum(a * b for a, b in zip(lp, w, strict=True))
        total += sum(w)
    return float("nan") if total == 0 else -weighted / total


def get_lr(model: str, is_lora: bool = True) -> float:
    """5e-5 (x10 for LoRA) scaled by `(2000 / hidden_size) ** 0.0775` for Qwen."""
    name = model.split(":")[0]
    if "qwen" not in name.lower() or name not in HIDDEN_SIZES:
        raise ValueError(f"no calibrated learning rate for {model}; pass one")
    lr = 5e-5 * (10.0 if is_lora else 1.0)
    return lr * (2000 / HIDDEN_SIZES[name]) ** 0.0775
