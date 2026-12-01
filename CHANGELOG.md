# Changelog

All notable changes to `feyn-sdk` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

- Runs belong to a project: `project=` on `ServiceClient` and `create_run`, `FEYN_PROJECT`, and `--project` on `feyn tune runs create` and `ls`.
- Checkpoints: `list_checkpoints`, `checkpoint_links` and `download_checkpoint` (SHA-256 checked), and `feyn tune checkpoints ls` and `download`.

## [0.1.0]

First release.

- `feyn.tune.ServiceClient`: create a training run with a budget, wait until it is ready, and stop it on exit.
- `TrainingClient` and `SamplingClient`: `forward_backward`, `forward`, `optim_step`, `save_state`,
  `load_state`, `save_weights_for_sampler`, `sample` and `compute_logprobs` over the Tinker protocol.
- `feyn.tune.recipes`: chat renderers for Qwen3.5, `train_sft`, dataset loaders and a SWE-smith split.
- `feyn` CLI: `feyn tune models ls`, `feyn tune estimate`, and `feyn tune runs ls|get|create|stop|metrics`, with `--json`.
- `feyn mcp`: the `/v1/tune` API as MCP tools for agents.
- Models: Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B and Qwen3.6-35B-A3B.
