<div align="center">

<img alt="Feyn SDK" src="https://raw.githubusercontent.com/feyninc/sdk/main/assets/banner.png">

<h3>Fine-tune open-weight models from your own training loop. Own the weights.</h3>

[![PyPI](https://img.shields.io/pypi/v/feyn-sdk.svg?color=C6531D)](https://pypi.org/project/feyn-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/feyn-sdk.svg?color=2F5A3C)](https://pypi.org/project/feyn-sdk/)
[![CI](https://github.com/feyninc/sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/feyninc/sdk/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-1B1714.svg)](https://github.com/feyninc/sdk/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-docs.feyn.ai-C6531D.svg)](https://docs.feyn.ai)

[Install](#install) ·
[Quickstart](#quickstart) ·
[Recipes](#recipes) ·
[CLI](#cli) ·
[Models](#models) ·
[Agents](#agents-mcp) ·
[Docs](https://docs.feyn.ai)

</div>

---

`feyn-sdk` is the Python SDK for [Feyn](https://feyn.ai). Its `feyn.tune` module trains LoRA
adapters on open-weight models. You write the training loop in plain Python on your laptop;
Feyn runs each `forward_backward`, `optim_step` and `sample` on GPUs it manages, and bills
you per token.

- **Your loop, our GPUs.** Low-level primitives (`forward_backward`, `optim_step`,
  `save_weights_for_sampler`, `sample`) let you write SFT, RL or anything in between.
- **Tinker-compatible.** The clients follow Tinker's API, so loops written for Tinker port
  with an import change.
- **Pay per token.** No GPU-hours and no idle bill. Usage comes out of your workspace credits.
- **Scriptable.** The `feyn` CLI lists, inspects and stops runs, with `--json` for scripts
  and agents. Errors carry a stable `code` and a `hint`, and run creation is idempotent.
- **Small.** The core needs only `httpx`. Recipes are an optional extra.
- **You own the result.** Save the adapter, sample from it, and keep the weights.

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

## Quickstart

One SFT step and a sample, written by hand:

```python
import feyn.tune as tune
from feyn.tune import AdamParams, Datum, ModelInput, SamplingParams

tokens = [...]  # a tokenized training example

with tune.ServiceClient() as service:  # stops the run on exit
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
Calls from one training client run in the order you submit them.

## Recipes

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
print(result.adapter_path)  # tinker://... saved adapter
```

`train_sft` renders each conversation with the model's chat template, trains only on
assistant turns by default, skips rows longer than `max_length`, and reports every step to
the run so you can read it back with `run.metrics()`.

For a quick pilot without your own data, `feyn.tune.recipes.swe.swe_smith_split()` loads
agent trajectories from SWE-smith. On Qwen3.5-9B, 13 steps (1.4M tokens, about 3 minutes of
training) took held-out NLL from 0.65 to 0.43.

## Models

| Model | Context |
|---|---:|
| `Qwen/Qwen3.5-2B` | 32K |
| `Qwen/Qwen3.5-4B` | 32K |
| `Qwen/Qwen3.5-9B` | 16K |
| `Qwen/Qwen3.8-27B` | 16K |
| `Qwen/Qwen3.6-35B-A3B` | 32K |

Usage is billed per token. See [pricing](https://docs.feyn.ai/tune/pricing) for current
prices, or price a job before you start it:

```python
tune.Client().estimate("Qwen/Qwen3.5-9B", train_tokens=2_000_000)
```

## Runs

A run is one LoRA adapter on one base model. `ServiceClient` creates a run per base model
and stops all of them when the `with` block ends. Save adapters with
`save_weights_for_sampler` before then.

To cap a run's spend, pass `budget_usd`: `tune.ServiceClient(budget_usd=10)`. A run also
stops on its own after a while with no calls, so a crashed script doesn't keep billing.

Every run belongs to a project. Pass `project="inbox-triage"` to `ServiceClient` (or set
`FEYN_PROJECT`). Runs without one go to the workspace's `default` project. The project's
Training tab in the dashboard lists its runs and checkpoints.

## Checkpoints

Weights you save with `save_weights_for_sampler` (adapters) or `save_state` (training state)
are copied to Feyn storage and kept after the run stops. List and download them:

```python
from feyn import tune

api = tune.ServiceClient().api
for checkpoint in api.list_checkpoints(run_id="run_..."):
    print(checkpoint["id"], checkpoint["status"], checkpoint["size_bytes"])
api.download_checkpoint("run_...", "sampler_weights/final", "adapter/")
```

Adapters download as `adapter_config.json` and `adapter_model.safetensors`, the PEFT format.
Downloads check each file's SHA-256.

## CLI

The `feyn` command manages runs from a terminal. It is a single binary and doesn't need
Python. On macOS and Linux:

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/feyninc/sdk/releases/latest/download/feyn-cli-installer.sh | sh
```

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/feyninc/sdk/releases/latest/download/feyn-cli-installer.ps1 | iex"
```

It reads your key from `FEYN_API_KEY`. Add `--json` to any command for the raw API response,
and `--help` to see its options.

List models and their context lengths:

```bash
feyn tune models ls
```

Price a job before you run it:

```bash
feyn tune estimate Qwen/Qwen3.5-9B --train-tokens 2000000
```

List your runs, newest first:

```bash
feyn tune runs ls --project default
```

```text
ID                                    MODEL            STATUS   SPEND  CREATED
run_d37be6eff5c8fece1ba5208665d37119  Qwen/Qwen3.5-9B  stopped  $1.86  2026-12-01 19:52
```

Show one run:

```bash
feyn tune runs get run_d37be6eff5c8fece1ba5208665d37119
```

Read its held-out evals:

```bash
feyn tune runs metrics run_d37be6eff5c8fece1ba5208665d37119 --event eval
```

Stop it:

```bash
feyn tune runs stop run_d37be6eff5c8fece1ba5208665d37119
```

List its checkpoints:

```bash
feyn tune checkpoints ls --run run_d37be6eff5c8fece1ba5208665d37119
```

Download the adapter:

```bash
feyn tune checkpoints download run_d37be6eff5c8fece1ba5208665d37119 sampler_weights/final -o adapter/
```

## Errors

Every API error raises `feyn.FeynError` with an HTTP `status`, a stable `code` and a `hint`
that says what to do:

```python
from feyn import FeynError

try:
    service.create_lora_training_client("Qwen/Qwen3.5-70B")
except FeynError as error:
    print(error.code, error.hint)  # unknown_model, pick one from GET /v1/tune/models
```

## Agents (MCP)

Feyn runs a hosted MCP server at `https://mcp.feyn.ai/mcp`. Connect any MCP client with your
API key. For Claude Code:

```bash
claude mcp add --transport http feyn https://mcp.feyn.ai/mcp --header "Authorization: Bearer $FEYN_API_KEY"
```

For clients configured with JSON, such as Cursor:

```json
{
  "mcpServers": {
    "feyn": {
      "url": "https://mcp.feyn.ai/mcp",
      "headers": {"Authorization": "Bearer fn_..."}
    }
  }
}
```

## Contributing

Bug reports and pull requests are welcome. Read [CONTRIBUTING.md](https://github.com/feyninc/sdk/blob/main/CONTRIBUTING.md) and our
[AI policy](https://github.com/feyninc/sdk/blob/main/AI_POLICY.md) first. Report security issues as described in
[SECURITY.md](https://github.com/feyninc/sdk/blob/main/SECURITY.md), not in public issues.

## License

[Apache-2.0](https://github.com/feyninc/sdk/blob/main/LICENSE). Feyn's API, docs and model weights you train are covered by the
[Feyn terms](https://feyn.ai/terms), not by this license.
