"""SWE-agent SFT data: resolved SWE-smith trajectories, held out by repository."""

from typing import Any

from feyn.tune.recipes.data import normalize_conversation, split_heldout

DATASET = "SWE-bench/SWE-smith-trajectories"


def swe_smith_rows(shards: int = 2, seed: int = 0) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = []
    for shard in range(shards):
        path = hf_hub_download(DATASET, f"data/train-{shard:05d}-of-00008.parquet", repo_type="dataset")
        for row in pq.read_table(path, columns=["messages", "instance_id", "resolved"]).to_pylist():
            messages = normalize_conversation(row["messages"]) if row["resolved"] else None
            if messages:
                rows.append({"instance_id": row["instance_id"], "messages": messages})
    return rows


def repo_of(row: dict[str, Any]) -> str:
    return row["instance_id"].split(".")[0]


def swe_smith_split(
    n_train: int = 512, n_heldout: int = 16, shards: int = 2, seed: int = 0
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Train/held-out rows where no repository appears on both sides."""
    rows = swe_smith_rows(shards, seed)
    fraction = n_heldout / max(len(rows), 1)
    train, held = split_heldout(rows, fraction, seed, group=repo_of, max_heldout=n_heldout)
    return train[:n_train], held
