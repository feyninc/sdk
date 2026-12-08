<div align="center">

<img alt="Feyn SDK" src="assets/banner.png">

<h3>The SDK for the Feyn platform.</h3>

[![PyPI](https://img.shields.io/pypi/v/feyn-sdk.svg?color=C6531D)](https://pypi.org/project/feyn-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/feyn-sdk.svg?color=2F5A3C)](https://pypi.org/project/feyn-sdk/)
[![CI](https://github.com/feyninc/sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/feyninc/sdk/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-1B1714.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-docs.feyn.ai-C6531D.svg)](https://docs.feyn.ai)

[Install](#install) ·
[Traces](#traces) ·
[Training](#training) ·
[CLI](#cli) ·
[Agents](#agents) ·
[Docs](https://docs.feyn.ai)

</div>

---

Connect to and use [Feyn](https://feyn.ai) from your code: send traces and scores from your
app, and fine-tune open-weight models from your own training loop. Python is available today;
TypeScript and Rust SDKs are coming.

The `feyn` [CLI](#cli) and the [hosted MCP server](#agents) cover the same platform from a
terminal or an agent.

- **Traces** (`feyn.trace`): record every model call with its messages, latency and cost,
  and score it, in a few lines.
- **Training** (`feyn.tune`): LoRA fine-tuning on GPUs Feyn manages via the Tune API, billed per
  token. Save the adapter and download the weights; they're yours.

## Install

```bash
uv pip install feyn-sdk
```

Add the `recipes` extra for chat renderers, the SFT recipe and dataset loaders:

```bash
uv pip install "feyn-sdk[recipes]"
```

In a uv project, use `uv add feyn-sdk`. Without uv, use `pip install feyn-sdk`. Python 3.11 or later.

Create an API key in the [Feyn dashboard](https://platform.feyn.ai) and export it:

```bash
export FEYN_API_KEY=fn_...
```

## Traces

Wrap a model call to write its trace, then score it. `project` is a project key from the
dashboard (or set `FEYN_PROJECT`):

```python
from openai import OpenAI
import feyn.trace

openai = OpenAI()
traces = feyn.trace.Client(project="inbox-triage")
messages = [{"role": "user", "content": "Subject: Invoice overdue ..."}]

with traces.start("run_123:decide", messages, metadata={"customer": "acme"}) as trace:
    response = openai.chat.completions.create(model="gpt-5", messages=messages)
    trace.complete(response)  # appends the reply and records latency

traces.score("run_123:decide", "correct", True)
```

The trace is written when the block ends, even if the call raises. To write one yourself, use
`traces.write(trace_key, messages, output=..., latency_ms=...)`; `traces.write_batch(...)`
writes thousands at once. See the [traces docs](https://docs.feyn.ai/observability/traces).

## Training

One SFT step and a sample, written by hand:

```python
import feyn.tune as tune
from feyn.tune import AdamParams, Datum, ModelInput, SamplingParams

tokens = [...]  # a tokenized training example

with tune.ServiceClient(project="quickstart") as service:  # stops the run on exit
    trainer = service.create_lora_training_client("Qwen/Qwen3.5-9B", rank=32)

    batch = [
        Datum(
            ModelInput.from_ints(tokens[:-1]),
            {"target_tokens": tokens[1:], "weights": [1.0] * (len(tokens) - 1)},
        )
    ]
    trainer.forward_backward(batch, loss_fn="cross_entropy").result()
    trainer.optim_step(AdamParams(learning_rate=1e-4)).result()

    sampler = trainer.save_weights_and_get_sampling_client()
    out = sampler.sample(
        ModelInput.from_ints(tokens[:32]), num_samples=1, sampling_params=SamplingParams(max_tokens=64)
    ).result()
    print(out.sequences[0].tokens)
```

Every call returns a future, so you can queue the next batch while the GPU works on this one.
Runs without a `project` go to the workspace's `default` project. Models and prices are in the
[docs](https://docs.feyn.ai/tune/pricing).

### Train on chat data

`feyn.tune.recipes` (install with `[recipes]`) turns chat data into training batches and runs
a full SFT loop with held-out evaluation:

```python
import feyn.tune as tune
from feyn.tune.recipes import SFTConfig, load_conversations, split_heldout, train_sft

rows, skipped = load_conversations("chats.jsonl")  # one {"messages": [...]} per line
train, heldout = split_heldout(rows, fraction=0.03)

with tune.ServiceClient() as service:
    trainer = service.create_lora_training_client("Qwen/Qwen3.5-9B")
    run = service.runs["Qwen/Qwen3.5-9B"]
    result = train_sft(trainer, "Qwen/Qwen3.5-9B", train, heldout, SFTConfig(max_train_seconds=1200), run=run)

print(result.heldout_nll)  # [(step, nll), ...]
print(result.adapter_path)  # feyn://<run_id>/sampler_weights/final
```

### Train on images

Qwen3.8-27B and Qwen3.6-35B-A3B also train on images (the vision tower stays frozen). Put
image parts in a message's content and give the renderer the model's image processor:

```python
from feyn.tune.recipes import conversation_to_datum, get_image_processor, get_renderer, get_tokenizer

model = "Qwen/Qwen3.8-27B"
renderer = get_renderer("qwen3_5", get_tokenizer(model), get_image_processor(model))
messages = [
    {"role": "user", "content": [{"type": "image", "image": "photo.png"}, {"type": "text", "text": "What color is this?"}]},
    {"role": "assistant", "content": "Red."},
]
datum = conversation_to_datum(messages, renderer)
```

`image` takes a PIL image, a file path, an `http(s)` URL or a `data:` URI. Each image becomes an
`ImageChunk` with `expected_tokens` set; image tokens bill as input tokens and get no loss weight.

`load_conversations` keeps image parts from JSONL rows (OpenAI-style `image_url` parts too), and
`train_sft` renders them with the model's image processor, so the SFT recipe above works on image
datasets unchanged. Relative image paths resolve against the JSONL file's directory.

### Checkpoints

Save training state (adapter + optimizer) to resume later, or save sampler weights for inference.
Saved checkpoints are kept after the run stops and can be downloaded in PEFT format with each
file's SHA-256 verified:

```python
from feyn import tune

# Inside a training loop:
saved = trainer.save_state("step-100").result()
trainer.load_state(saved.path).result()  # resumes adapter + optimizer state

adapter = trainer.save_weights_for_sampler("final").result()
sampler = trainer.create_sampling_client(adapter.path)  # feyn://<run_id>/sampler_weights/final

# List and download saved checkpoints:
api = tune.Client()
for checkpoint in api.list_checkpoints(run_id="run_..."):
    print(checkpoint["id"], checkpoint["status"])
api.download_checkpoint("run_...", "sampler_weights/final", "adapter/")
```

### Models and cost estimates

Use `feyn.tune.Client()` to list available models and estimate run costs before starting a GPU:

```python
from feyn import tune

api = tune.Client()
for model in api.list_models():
    print(model["id"])

estimate = api.estimate("Qwen/Qwen3.5-9B", train_tokens=2_000_000)
print(estimate)
```

## CLI

The `feyn` command manages runs from a terminal. It is a single binary and doesn't need
Python. On macOS and Linux:

```bash
curl -fsSL https://feyn.ai/install.sh | sh
```

On Windows:

```powershell
irm https://feyn.ai/install.ps1 | iex
```

Or with Cargo: `cargo install feyn-cli`.

It reads your key from `FEYN_API_KEY`. Add `--json` to any command for the raw API response,
and `--help` to see its options.

List your runs:

```bash
feyn tune runs ls
```

Read a run's held-out evals:

```bash
feyn tune runs metrics run_... --event eval
```

Stop a run:

```bash
feyn tune runs stop run_...
```

Download an adapter:

```bash
feyn tune checkpoints download run_... sampler_weights/final -o adapter/
```

## Agents

Feyn runs a hosted MCP server at `https://mcp.feyn.ai/mcp`. For Claude Code:

```bash
claude mcp add --transport http feyn https://mcp.feyn.ai/mcp --header "Authorization: Bearer $FEYN_API_KEY"
```

## Contributing

Open an [issue](https://github.com/feyninc/sdk/issues) for bugs and feature requests;
maintainers make the code changes. See [CONTRIBUTING.md](CONTRIBUTING.md). Report security
issues as described in [SECURITY.md](SECURITY.md), not in public issues.

## License

[Apache-2.0](LICENSE). Feyn's API, docs and model weights you train are covered by the
[Feyn terms](https://feyn.ai/terms), not by this license.
