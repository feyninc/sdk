<div align="center">

<img alt="Feyn SDK" src="https://raw.githubusercontent.com/feyninc/sdk/main/assets/banner.png">

<h3>Fine-tune open-weight models from your own training loop. Own the weights.</h3>

[![PyPI](https://img.shields.io/pypi/v/feyn-sdk.svg?color=C6531D)](https://pypi.org/project/feyn-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/feyn-sdk.svg?color=2F5A3C)](https://pypi.org/project/feyn-sdk/)
[![CI](https://github.com/feyninc/sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/feyninc/sdk/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-1B1714.svg)](https://github.com/feyninc/sdk/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-docs.feyn.ai-C6531D.svg)](https://docs.feyn.ai/tune/overview)

[Install](#install) ·
[Quickstart](#quickstart) ·
[Train on chat data](#train-on-chat-data) ·
[Checkpoints](#checkpoints) ·
[CLI](#cli) ·
[Agents](#agents) ·
[Docs](https://docs.feyn.ai/tune/overview)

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
- **You own the result.** Save the adapter, sample from it, and download the weights.

Models, prices and limits are in the [docs](https://docs.feyn.ai/tune/pricing).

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
Runs without a `project` go to the workspace's `default` project.

## Train on chat data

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

## Checkpoints

Saved adapters and training state are kept after the run stops. Download an adapter in PEFT
format, with each file's SHA-256 checked:

```python
from feyn import tune

api = tune.ServiceClient().api
for checkpoint in api.list_checkpoints(run_id="run_..."):
    print(checkpoint["id"], checkpoint["status"])
api.download_checkpoint("run_...", "sampler_weights/final", "adapter/")
```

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
maintainers make the code changes. See [CONTRIBUTING.md](https://github.com/feyninc/sdk/blob/main/CONTRIBUTING.md). Report security
issues as described in [SECURITY.md](https://github.com/feyninc/sdk/blob/main/SECURITY.md), not in public issues.

## License

[Apache-2.0](https://github.com/feyninc/sdk/blob/main/LICENSE). Feyn's API, docs and model weights you train are covered by the
[Feyn terms](https://feyn.ai/terms), not by this license.
