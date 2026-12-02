# feyn

The command line for [Feyn](https://feyn.ai). List models, price jobs, create and stop
training runs, read their metrics, and download saved adapters.

Install on macOS and Linux:

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/feyninc/sdk/releases/latest/download/feyn-cli-installer.sh | sh
```

Or build it from source:

```bash
cargo install --git https://github.com/feyninc/sdk feyn-cli
```

Set your key and list the models you can train:

```bash
export FEYN_API_KEY=fn_...
```

```bash
feyn tune models ls
```

Run `feyn --help` for every command. Add `--json` to any command for the raw API response.
`feyn completions <shell>` prints a completion script for bash, zsh, fish or PowerShell.

See the [SDK README](https://github.com/feyninc/sdk#cli) for more examples. Licensed under
[Apache-2.0](https://github.com/feyninc/sdk/blob/main/LICENSE).
