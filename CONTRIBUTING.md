# Contributing to feyn-sdk

Thanks for helping. We take contributions as issues; maintainers write and merge the code.
We close pull requests from outside the team, with a link back to this page. Please also read
the [code of conduct](CODE_OF_CONDUCT.md).

## Issues

- **Bugs:** include the SDK or CLI version, your Python version or OS, the code or command
  you ran, and the full error, with the `code` and `hint` of any `FeynError`. Remove your
  API key.
- **Features:** describe what you're trying to do and what's in the way. A short example of
  the code you wish you could write helps most.
- **Security:** don't open an issue. Follow [SECURITY.md](SECURITY.md).

If you used AI to draft an issue, check every claim in it and cut it to what matters. See the
[AI policy](AI_POLICY.md).

## For maintainers

The Python package lives in `python/` and uses [uv](https://docs.astral.sh/uv/). The `feyn`
command line lives in `cli/` and is written in Rust.

```bash
cd python
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

From the repo root, for the CLI:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

CI runs the same checks, with Python 3.11, 3.12 and 3.13. Tests never touch the network or a
GPU: the Python clients run against `httpx.MockTransport`, and the CLI against `mockito`.

- **Keep the core small.** `feyn`, `feyn.trace` and `feyn.tune` depend only on `httpx`. Anything heavier
  goes behind the `[recipes]` extra.
- **Keep the training API stable.** Don't rename client methods, arguments or return types.
- **Keep the CLI in step.** A `/v1/tune` route the CLI should expose gets a command in
  `cli/src/lib.rs`, with the API response as its `--json` output.
- **Type everything.** `ty check` and ruff's `ANN` rules pass without ignores.
- Use [Conventional Commits](https://www.conventionalcommits.org/) titles, and add user-facing
  changes to `CHANGELOG.md` under `Unreleased`.

To release, bump `python/src/feyn/_version.py`, `python/pyproject.toml` and
`cli/Cargo.toml`, move the `Unreleased` changelog entries under the new version, tag
`vX.Y.Z`. The tag builds the CLI binaries and creates the GitHub release, then publishes
`feyn-sdk` to PyPI (`PYPI_API_TOKEN`), `feyn-cli` to crates.io (`CARGO_REGISTRY_TOKEN`), and
copies the binaries to R2 for feyn.ai/install.sh (`FEYN_R2_ACCESS_KEY_ID`,
`FEYN_R2_SECRET_ACCESS_KEY`).

## License

By contributing, you agree that your contributions are licensed under the
[Apache-2.0 license](LICENSE).
