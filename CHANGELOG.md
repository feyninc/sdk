# Changelog

All notable changes to `feyn-sdk` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## 0.3.1

- `load_conversations` and `normalize_conversation` keep image parts (`{"type": "image"}` and
  OpenAI-style `image_url`) instead of dropping them. Relative image paths in a local JSONL
  file resolve against the file's directory.
- `train_sft` renders image conversations with the model's image processor.

## 0.3.0

- Image inputs for Tune on Qwen3.8-27B and Qwen3.6-35B-A3B: `feyn.tune.ImageChunk` in
  `ModelInput`, image content parts in the Qwen3.5 renderer (`ImageProcessor`), and SFT
  examples that keep images with zero loss weight.
- `feyn.tune.recipes` needs Pillow for images; it comes with the `recipes` extra.

## 0.2.0

- Breaking: the 0.1.0 names are gone. Use `feyn.tune.Connection`, `Run.training_url` and the
  `FEYN_TRAINING_URL` recipe variable. Checkpoint paths are `feyn://<run_id>/<kind>/<name>`.

## 0.1.1

- Checkpoint paths are `feyn://<run_id>/<kind>/<name>`. Paths from 0.1.0 still load.
- The connection class is `feyn.tune.Connection`, the run's server URL is `Run.training_url`, and
  training-server errors have the code `training_error`.

## [0.1.0]

First release.

- `feyn.trace.Client`: write traces and scores to a project. `start()` times a model call and
  writes its trace on exit, taking the reply from an OpenAI chat completion; `write_batch` sends
  up to 5,000 items per request.
- `feyn.tune.ServiceClient`: create a training run (with an optional budget), wait until it is ready, and stop it on exit.
- `TrainingClient` and `SamplingClient`: `forward_backward`, `forward`, `optim_step`, `save_state`,
  `load_state`, `save_weights_for_sampler`, `sample` and `compute_logprobs` over the Tune API.
- `feyn.tune.recipes`: chat renderers for Qwen3.5, `train_sft`, dataset loaders and a SWE-smith split.
- `feyn`, a command line written in Rust and installed with `curl -fsSL https://feyn.ai/install.sh | sh`: `feyn tune models ls`, `feyn tune estimate`,
  `feyn tune runs ls|get|create|stop|metrics` and `feyn tune checkpoints ls|download`, with `--json`.
- Runs belong to a project: `project=` on `ServiceClient` and `create_run`, `FEYN_PROJECT`, and `--project` in the CLI.
- Checkpoints: `list_checkpoints`, `checkpoint_links` and `download_checkpoint` (SHA-256 checked).
- Models: Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B and Qwen3.6-35B-A3B.
