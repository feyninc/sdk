import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

Message = dict[str, str]
ROLES = ("system", "user", "assistant")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def normalize_conversation(messages: Any) -> list[Message] | None:
    """Plain `{role, content}` messages ending in an assistant turn, else None."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    out = []
    for message in messages or []:
        role, content = message.get("role"), _text(message.get("content"))
        if role not in ROLES or not content:
            return None
        out.append({"role": role, "content": content})
    return out if out and out[-1]["role"] == "assistant" else None


def _lines(source: str) -> Iterable[str]:
    if source.startswith(("http://", "https://")):
        with httpx.stream("GET", source, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            yield from response.iter_lines()
    else:
        with Path(source).expanduser().open() as handle:
            yield from handle


def load_conversations(source: str | Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Rows with a normalized `messages` list from a JSONL path/URL or row iterable.

    Returns `(rows, skipped)`; rows without a valid conversation are skipped.
    """
    rows, skipped = [], 0
    items = (
        (json.loads(line) for line in _lines(source) if line.strip()) if isinstance(source, str) else source
    )
    for row in items:
        messages = normalize_conversation(row.get("messages"))
        if messages is None:
            skipped += 1
            continue
        rows.append({**row, "messages": messages})
    return rows, skipped


def split_heldout(
    rows: list[dict[str, Any]],
    fraction: float = 0.03,
    seed: int = 0,
    group: Callable[[dict[str, Any]], str] | None = None,
    max_heldout: int = 64,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic train/held-out split. With `group`, a group never spans both sides."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    target = min(max_heldout, max(1, round(len(rows) * fraction))) if fraction > 0 else 0
    if group is None:
        return rows[target:], rows[:target]
    keys = sorted({group(row) for row in rows})
    random.Random(seed).shuffle(keys)
    held_keys: set[str] = set()
    held: list[dict[str, Any]] = []
    for key in keys:
        if len(held) >= target:
            break
        held_keys.add(key)
        held += [row for row in rows if group(row) == key]
    return [row for row in rows if group(row) not in held_keys], held[:max_heldout]
