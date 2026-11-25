"""Managed job entry point, run on the training box by the Feyn worker.

FEYN_JOB=<base64 JSON spec> FEYN_TINKER_URL=http://127.0.0.1:8000 python -m feyn.tune.recipes.job
"""

import base64
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

HOME = Path(os.environ.get("FEYN_HOME", "/root/feyn"))
SFT_FIELDS = (
    "batch_size",
    "max_steps",
    "max_train_seconds",
    "epochs",
    "learning_rate",
    "max_length",
    "train_on",
    "eval_every",
    "samples",
)


def write_state(**state: Any) -> None:
    tmp = HOME / "job_state.json.tmp"
    tmp.write_text(json.dumps({**state, "updated_at": time.time()}))
    tmp.replace(HOME / "job_state.json")


def main() -> None:
    import tinker

    from feyn.tune.recipes import SFTConfig, load_conversations, split_heldout, train_sft

    spec = json.loads(base64.b64decode(os.environ["FEYN_JOB"]))
    base_model = os.environ["FEYN_BASE_MODEL"]
    rank = int(os.environ.get("FEYN_LORA_RANK", "32"))
    metrics = (HOME / "metrics.jsonl").open("a")
    started = time.time()

    def log(event: dict[str, Any]) -> None:
        event["t"] = round(time.time() - started, 1)
        metrics.write(json.dumps(event) + "\n")
        metrics.flush()
        if event["event"] in ("train", "heldout"):
            write_state(status="running", **{k: event.get(k) for k in ("step", "nll")}, last=event["event"])

    write_state(status="loading_data")
    try:
        recipe = spec.get("recipe", "sft")
        if recipe == "swe_smith":
            from feyn.tune.recipes.swe import swe_smith_split

            train, held = swe_smith_split(spec.get("n_train", 512), spec.get("n_heldout", 16))
            spec.setdefault("train_on", "all_assistant")
        elif recipe == "sft":
            rows, skipped = load_conversations(spec["dataset_url"])
            log({"event": "dataset", "rows": len(rows), "skipped_invalid": skipped})
            train, held = split_heldout(rows, spec.get("heldout_fraction", 0.03), spec.get("seed", 0))
        else:
            raise ValueError(f"unknown recipe {recipe!r}")
        config = SFTConfig(**{k: spec[k] for k in SFT_FIELDS if spec.get(k) is not None})
        service = tinker.ServiceClient(base_url=os.environ["FEYN_TINKER_URL"])
        training_client = service.create_lora_training_client(base_model=base_model, rank=rank)
        write_state(status="running")
        result = train_sft(training_client, base_model, train, held, config, log)
        write_state(status="succeeded", **result.as_dict())
    except Exception as error:
        log({"event": "error", "error": repr(error), "traceback": traceback.format_exc()[-4000:]})
        write_state(status="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
