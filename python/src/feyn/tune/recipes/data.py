import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

Message = dict[str, Any]
Content = str | list[dict[str, str]]
ROLES = ("system", "user", "assistant")


def _image(part: dict[str, Any]) -> str | None:
    if part.get("type") == "image":
        return part.get("image")
    if part.get("type") == "image_url":
        url = part.get("image_url")
        return url.get("url") if isinstance(url, dict) else url
    return None


def _content(content: Any) -> Content:
    """Text content as one string; content with images as text and image parts in order."""
    if not isinstance(content, list):
        return content or ""
    parts = [part for part in content if isinstance(part, dict)]
    if not any(_image(part) for part in parts):
        return "".join(part.get("text", "") for part in parts)
    out = []
    for part in parts:
        if image := _image(part):
            out.append({"type": "image", "image": image})
        elif part.get("text"):
            out.append({"type": "text", "text": part["text"]})
    return out


def normalize_conversation(messages: Any) -> list[Message] | None:
    """`{role, content}` messages ending in an assistant turn, else None.

    Content is a string, or a list of `{"type": "text"}` and `{"type": "image"}` parts when
    the message has images (`image_url` parts become image parts)."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    out = []
    for message in messages or []:
        role, content = message.get("role"), _content(message.get("content"))
        if role not in ROLES or not content:
            return None
        out.append({"role": role, "content": content})
    return out if out and out[-1]["role"] == "assistant" else None


def _resolve_images(messages: list[Message], base: Path) -> list[Message]:
    for message in messages:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if (
                    part["type"] == "image"
                    and ":" not in part["image"]
                    and not Path(part["image"]).is_absolute()
                ):
                    part["image"] = str(base / part["image"])
    return messages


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

    Returns `(rows, skipped)`; rows without a valid conversation are skipped. Relative image
    paths in a local JSONL file are resolved against the file's directory.
    """
    rows, skipped = [], 0
    local = isinstance(source, str) and not source.startswith(("http://", "https://"))
    base = Path(source).expanduser().parent if local else None
    items = (
        (json.loads(line) for line in _lines(source) if line.strip()) if isinstance(source, str) else source
    )
    for row in items:
        messages = normalize_conversation(row.get("messages"))
        if messages is None:
            skipped += 1
            continue
        rows.append({**row, "messages": _resolve_images(messages, base) if base else messages})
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
