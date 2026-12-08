import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from feyn._http import FeynError
from feyn.tune.recipes.renderers import (
    RENDERERS,
    TrainOnWhat,
    get_image_processor,
    get_renderer,
    get_tokenizer,
    recommended_renderer_name,
)
from feyn.tune.recipes.supervised import compute_mean_nll, conversation_to_datum, get_lr
from feyn.tune.types import AdamParams, Datum, SamplingParams

TRAIN_ON = {
    "last_assistant": TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    "all_assistant": TrainOnWhat.ALL_ASSISTANT_MESSAGES,
}


@dataclass
class SFTConfig:
    batch_size: int = 8
    max_steps: int | None = None
    max_train_seconds: float | None = None
    epochs: int = 1
    learning_rate: float | None = None
    min_lr_fraction: float = 0.1
    max_length: int = 16384
    train_on: str = "last_assistant"
    eval_every: int = 10
    samples: int = 4
    sample_max_tokens: int = 400
    save_name: str = "final"
    renderer: str | None = None


@dataclass
class SFTResult:
    steps: int = 0
    tokens: int = 0
    train_seconds: float = 0
    heldout_nll: list[tuple[int, float]] = field(default_factory=list)
    adapter_path: str | None = None
    skipped_too_long: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _nll(output: Any, datums: list[Datum]) -> float:
    return compute_mean_nll(
        [item["logprobs"] for item in output.loss_fn_outputs],
        [datum.loss_fn_inputs["weights"] for datum in datums],
    )


def _has_reasoning(rows: list[dict[str, Any]]) -> bool:
    return any(
        message.get("thinking") or "<think>" in str(message.get("content", ""))
        for row in rows
        for message in row["messages"]
        if message.get("role") == "assistant"
    )


def _has_images(rows: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(message.get("content"), list)
        and any(part.get("type") == "image" for part in message["content"])
        for row in rows
        for message in row["messages"]
    )


def pick_renderer(base_model: str, rows: list[dict[str, Any]]) -> str:
    """The model's recommended renderer, or its thinking-disabled variant when no
    assistant turn has reasoning. Training answers without reasoning under a thinking
    renderer teaches the model to close an empty think block that the generation
    prompt never opens the same way, and trained samples loop on `</think>`."""
    name = recommended_renderer_name(base_model)
    plain = f"{name}_disable_thinking"
    if _has_reasoning(rows) or plain not in RENDERERS:
        return name
    return plain


def _reporting(log: Callable[[dict[str, Any]], None], run: Any) -> Callable[[dict[str, Any]], None]:
    if run is None:
        return log
    warned = False

    def both(event: dict[str, Any]) -> None:
        nonlocal warned
        log(event)
        try:
            run.log_metrics([event])
        except FeynError as error:
            if not warned:
                warned = True
                log({"event": "warning", "message": f"could not report metrics to {run.id}: {error}"})

    return both


def train_sft(
    training_client: Any,
    base_model: str,
    train_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    config: SFTConfig | None = None,
    log: Callable[[dict[str, Any]], None] = print,
    run: Any = None,
) -> SFTResult:
    """Cross-entropy LoRA SFT with held-out NLL from step 0 and base-vs-trained samples.

    `train_rows`/`heldout_rows` hold `messages` lists (see `load_conversations`).
    Emits one dict per event to `log`: config, heldout, train, sample, saved, done.
    With `run` (a `feyn.tune.Run`), events are also reported to the run so
    `GET /v1/tune/runs/{id}/metrics` shows them.
    """
    config = config or SFTConfig()
    log = _reporting(log, run)
    if config.train_on not in TRAIN_ON:
        raise ValueError(f"train_on must be one of {sorted(TRAIN_ON)}")
    renderer_name = config.renderer or pick_renderer(base_model, train_rows)
    image_processor = get_image_processor(base_model) if _has_images(train_rows + heldout_rows) else None
    renderer = get_renderer(renderer_name, get_tokenizer(base_model), image_processor)
    try:
        lr = config.learning_rate or get_lr(base_model)
    except ValueError:
        lr = 2e-4
    train_on = TRAIN_ON[config.train_on]
    result = SFTResult()

    def to_datum(row: dict[str, Any]) -> Datum | None:
        datum = conversation_to_datum(row["messages"], renderer, None, train_on)
        if datum.model_input.length > config.max_length:
            result.skipped_too_long += 1
            return None
        return datum

    train = [d for d in map(to_datum, train_rows) if d is not None]
    held = [d for d in map(to_datum, heldout_rows) if d is not None]
    if not train:
        raise ValueError("no training rows fit max_length")
    steps_per_epoch = len(train) // config.batch_size or 1
    total_steps = steps_per_epoch * config.epochs
    if config.max_steps:
        total_steps = min(total_steps, config.max_steps)
    log(
        {
            "event": "config",
            "model": base_model,
            "lr": lr,
            "n_train": len(train),
            "n_heldout": len(held),
            "planned_steps": total_steps,
            "skipped_too_long": result.skipped_too_long,
            **asdict(config),
            "renderer": renderer_name,
        }
    )

    def eval_heldout(step: int) -> None:
        if not held:
            return
        started = time.time()
        nll = _nll(training_client.forward(held, loss_fn="cross_entropy").result(), held)
        result.heldout_nll.append((step, nll))
        log({"event": "heldout", "step": step, "nll": nll, "secs": round(time.time() - started, 1)})

    prompts = []
    for row in heldout_rows:
        if len(prompts) == config.samples:
            break
        prompt = renderer.build_generation_prompt(row["messages"][:-1])
        if prompt.length + config.sample_max_tokens <= config.max_length:
            prompts.append(prompt)

    def sample(tag: str) -> None:
        if not prompts:
            return
        client = training_client.save_weights_and_get_sampling_client()
        params = SamplingParams(
            max_tokens=config.sample_max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
        )
        futures = [client.sample(p, num_samples=1, sampling_params=params) for p in prompts]
        for i, future in enumerate(futures):
            message, _ = renderer.parse_response(future.result().sequences[0].tokens)
            log({"event": "sample", "tag": tag, "i": i, "text": message["content"]})

    eval_heldout(0)
    sample("base")
    started = time.time()
    while result.steps < total_steps:
        if config.max_train_seconds and time.time() - started > config.max_train_seconds:
            break
        step_started = time.time()
        offset = (result.steps % steps_per_epoch) * config.batch_size
        batch = train[offset : offset + config.batch_size]
        lr_now = lr * max(config.min_lr_fraction, 1 - result.steps / total_steps)
        forward_backward = training_client.forward_backward(batch, loss_fn="cross_entropy")
        optim = training_client.optim_step(AdamParams(learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-8))
        output = forward_backward.result()
        optim.result()
        tokens = sum(datum.model_input.length for datum in batch)
        result.tokens += tokens
        result.steps += 1
        seconds = time.time() - step_started
        log(
            {
                "event": "train",
                "step": result.steps,
                "nll": _nll(output, batch),
                "tokens": tokens,
                "lr": lr_now,
                "secs": round(seconds, 1),
                "tok_per_s": round(tokens / seconds),
            }
        )
        if result.steps % config.eval_every == 0 and result.steps < total_steps:
            eval_heldout(result.steps)
    result.train_seconds = round(time.time() - started, 1)
    eval_heldout(result.steps)
    sample("trained")
    result.adapter_path = training_client.save_weights_for_sampler(name=config.save_name).result().path
    log({"event": "saved", "path": result.adapter_path})
    log({"event": "done", **result.as_dict()})
    return result
