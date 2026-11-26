"""Supervised building blocks: conversation to `Datum`, mean NLL, recommended LR.

Same semantics as tinker-cookbook's `conversation_to_datum`, `compute_mean_nll` and
`hyperparam_utils.get_lr`."""

from collections.abc import Sequence
from typing import Literal

from feyn.tune.recipes.renderers import Message, Qwen3_5Renderer, TrainOnWhat
from feyn.tune.types import Datum, ModelInput, TensorData

# Hidden sizes for the LR rule; Qwen3.5 configs nest them under text_config.
HIDDEN_SIZES = {
    "Qwen/Qwen3.5-2B": 2048,
    "Qwen/Qwen3.5-4B": 2560,
    "Qwen/Qwen3.5-9B": 4096,
    "Qwen/Qwen3.5-27B": 5120,
    "Qwen/Qwen3.5-35B-A3B": 2048,
}


def datum_from_model_input_weights(
    model_input: ModelInput,
    weights: Sequence[float],
    max_length: int | None = None,
    reduction: Literal["none", "mean"] = "none",
) -> Datum:
    """Next-token targets: input `tokens[:-1]`, `target_tokens` `tokens[1:]`, weights
    shifted to match. `reduction="mean"` scales an example's weights to sum to 1."""
    tokens = model_input.to_ints()
    if max_length is not None:
        tokens = tokens[:max_length]
    targets = tokens[1:]
    shifted = [float(w) for w in weights[1 : len(targets) + 1]]
    if reduction == "mean":
        total = sum(shifted)
        if total > 0:
            shifted = [w / total for w in shifted]
    elif reduction != "none":
        raise ValueError(f"unknown reduction {reduction!r}")
    return Datum(
        ModelInput.from_ints(tokens[:-1]),
        {
            "weights": TensorData(shifted, "float32", [len(shifted)]),
            "target_tokens": TensorData(targets, "int64", [len(targets)]),
        },
    )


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
