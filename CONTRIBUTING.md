# Contributing to feyn-sdk

Thanks for helping. This guide covers setup, checks and what we look for in a pull request.
Please also read the [AI policy](AI_POLICY.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs:** open an issue with the SDK version, Python version, the code you ran and the
  full error, including the `code` and `hint` of any `FeynError`. Remove your API key.
- **Features:** open an issue first so we can agree on the shape before you write code.
  Small fixes (typos, docs, clear bugs) can go straight to a pull request.

## Setup

The Python package lives in `python/` and uses [uv](https://docs.astral.sh/uv/). The `feyn`
command line lives in `cli/` and is written in Rust.

```bash
git clone https://github.com/feyninc/sdk.git
cd sdk/python
uv sync --all-extras
```

## Checks

Run these before you push. CI runs the same ones on Python 3.11, 3.12 and 3.13.

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

For the CLI, run these from the repo root:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`pytest` runs the tests in parallel with pytest-xdist. Unit tests never touch the network
or a GPU. They run the clients against fake servers
built on `httpx.MockTransport` (see `tests/test_client.py`); the CLI tests use `mockito`. To try a change against the
real API, set `FEYN_API_KEY` and run a small script with a low `budget_usd`. Don't add tests
that spend money.

## Code

- **Keep the core small.** `feyn` and `feyn.tune` depend only on `httpx`. Anything heavier
  goes behind an extra (`[recipes]`) and is imported only where it is used.
- **Match Tinker's API.** Client method names, arguments and return types follow Tinker's,
  so existing training loops keep working. A change that breaks that needs an issue first.
- **Write it yourself.** Don't copy code from other SDKs or training frameworks, even with
  small edits. Matching an API's behavior is fine; copying its implementation isn't.
- **Errors tell the user what to do.** Raise `FeynError` with a stable `code` and a `hint`.
- **Keep the CLI in step.** A new `/v1/tune` route the CLI should expose gets a command in
  `cli/src/lib.rs`, with the same `--json` output as the API response.
- **Type everything.** Annotate every function, tests included; `ty check` and ruff's `ANN`
  rules must pass without ignores. Give public functions a short docstring that says what
  they return.
- **Comments explain why,** not what. Prefer a clear name to a comment.

## Pull requests

- Keep one change per pull request, with a title in the
  [Conventional Commits](https://www.conventionalcommits.org/) style, for example
  `fix(tune): retry retrieve_future on 408`.
- The description says what changed, why, and how you tested it. Say what you ran against
  the real API, if anything.
- Add a test for every behavior a user would notice if it broke.
- Add a line to `CHANGELOG.md` under `Unreleased` for user-facing changes.
- State any AI assistance, as the [AI policy](AI_POLICY.md) requires.

A maintainer reviews every pull request. We may ask for changes or close a pull request
that doesn't fit the project, and we'll say why.

## Releases

Maintainers release from `main`: bump `python/src/feyn/_version.py` and
`python/pyproject.toml`, move the `Unreleased` changelog entries under the new version,
tag `vX.Y.Z`, and publish to PyPI.

## License

By contributing, you agree that your contributions are licensed under the
[Apache-2.0 license](LICENSE).
