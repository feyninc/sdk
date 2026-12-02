# Changelog

All notable changes to `feyn-sdk` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## 0.1.2

- `from feyn.tune import TinkerConnection` works again. 0.1.1 dropped it by mistake.

## 0.1.1

- Checkpoint paths are `feyn://<run_id>/<kind>/<name>`. Paths from 0.1.0 still load.
- `feyn.tune.Connection` replaces `TinkerConnection` (the old name still works), `Run.training_url`
  replaces `tinker_base_url`, and training-server errors have the code `training_error`.

## [0.1.0]

First release.

- `feyn.trace.Client`: write traces and scores to a project. `start()` times a model call and
  writes its trace on exit, taking the reply from an OpenAI chat completion; `write_batch` sends
  up to 5,000 items per request.
- `feyn.tune.ServiceClient`: create a training run (with an optional budget), wait until it is ready, and stop it on exit.
- `TrainingClient` and `SamplingClient`: `forward_backward`, `forward`, `optim_step`, `save_state`,
  `load_state`, `save_weights_for_sampler`, `sample` and `compute_logprobs` over the Tinker protocol.
- `feyn.tune.recipes`: chat renderers for Qwen3.5, `train_sft`, dataset loaders and a SWE-smith split.
- `feyn`, a command line written in Rust and installed with `curl -fsSL https://feyn.ai/install.sh | sh`: `feyn tune models ls`, `feyn tune estimate`,
  `feyn tune runs ls|get|create|stop|metrics` and `feyn tune checkpoints ls|download`, with `--json`.
- Runs belong to a project: `project=` on `ServiceClient` and `create_run`, `FEYN_PROJECT`, and `--project` in the CLI.
- Checkpoints: `list_checkpoints`, `checkpoint_links` and `download_checkpoint` (SHA-256 checked).
- Models: Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B and Qwen3.6-35B-A3B.
