# feyn-sdk

The Feyn Python SDK. `pip install feyn-sdk`, then `import feyn`.

- `feyn.tune`: Tinker-style LoRA training on Feyn-managed GPUs.
- `feyn mcp`: the same operations as MCP tools, for agents.

## Quickstart

```bash
pip install "feyn-sdk[recipes]"
export FEYN_API_KEY=fn_...
```

Write your own loop. Clients follow Tinker's API (`forward_backward`, `optim_step`, `sample`, ...):

```python
import feyn.tune as tune

with tune.ServiceClient(budget_usd=10) as svc:  # stops the run on exit
    tc = svc.create_lora_training_client("Qwen/Qwen3.5-9B", rank=32)  # waits until the run is ready
    tc.forward_backward(batch, loss_fn="cross_entropy").result()
    tc.optim_step(tune.AdamParams(learning_rate=1e-4)).result()
    path = tc.save_weights_for_sampler(name="final").result().path
```

Or use a built-in recipe:

```python
from feyn.tune.recipes import SFTConfig, load_conversations, split_heldout, train_sft

rows, _ = load_conversations("chats.jsonl")  # {"messages": [...]} per line
train, held = split_heldout(rows, fraction=0.03)
with tune.ServiceClient(budget_usd=10) as svc:
    tc = svc.create_lora_training_client("Qwen/Qwen3.5-9B")
    train_sft(tc, "Qwen/Qwen3.5-9B", train, held, SFTConfig(max_train_seconds=1200))
```

Or hand the whole job to Feyn (it runs the same recipe and stops when done):

```python
api = tune.Client()
run = api.create_run(
    "Qwen/Qwen3.5-9B",
    budget_usd=5,
    job={"recipe": "sft", "dataset_url": "https://.../chats.jsonl", "max_train_seconds": 1200},
)
run.wait()
for event in run.metrics():
    print(event)
```

## Limits

- **Budget:** every run needs `budget_usd`. The run stops when spend reaches it.
- **Idle stop:** a run with no API calls for `idle_timeout_s` (default 15 min) stops.
- **Adapters:** v0 keeps adapters on the box. Download them before the run stops.

## MCP

```json
{"mcpServers": {"feyn": {"command": "uvx", "args": ["--from", "feyn-sdk[mcp]", "feyn", "mcp"],
  "env": {"FEYN_API_KEY": "fn_..."}}}}
```

Tools: `tune_list_models`, `tune_estimate`, `tune_start_job`, `tune_get_run`,
`tune_list_runs`, `tune_get_metrics`, `tune_stop_run`.
