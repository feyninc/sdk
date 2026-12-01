"""`feyn` command line: `feyn tune runs ls`, `feyn tune runs get <id>`, `feyn mcp`, ..."""

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from feyn._http import FeynError, HTTPClient
from feyn.tune._api import TuneAPI

Columns = list[tuple[str, Callable[[dict[str, Any]], Any]]]


def _usd(value: Any) -> str:
    return "" if value is None else f"${value:,.2f}"


def _time(value: Any) -> str:
    return "" if value is None else datetime.fromtimestamp(value, UTC).strftime("%Y-%m-%d %H:%M")


def _size(value: Any) -> str:
    if value is None:
        return "-"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return "-"


def _rate(name: str) -> Callable[[dict[str, Any]], Any]:
    return lambda model: (model.get("usd_per_million_tokens") or {}).get(name, "")


MODEL_COLUMNS: Columns = [
    ("MODEL", lambda m: m["name"]),
    ("CONTEXT", lambda m: m.get("max_length", "")),
    ("TRAIN $/1M", _rate("train")),
    ("PROMPT $/1M", _rate("prompt")),
    ("CACHED $/1M", _rate("cached_prompt")),
    ("SAMPLE $/1M", _rate("sample")),
]
RUN_COLUMNS: Columns = [
    ("ID", lambda r: r["id"]),
    ("MODEL", lambda r: r.get("base_model", "")),
    ("STATUS", lambda r: r.get("status", "")),
    ("SPEND", lambda r: _usd(r.get("spend_usd"))),
    ("CREATED", lambda r: _time(r.get("created_at"))),
]
CHECKPOINT_COLUMNS: Columns = [
    ("ID", lambda c: c["id"]),
    ("RUN", lambda c: c.get("run_id", "")),
    ("KIND", lambda c: c.get("kind", "")),
    ("STATUS", lambda c: c.get("status", "")),
    ("SIZE", lambda c: _size(c.get("size_bytes"))),
    ("SAVED", lambda c: _time(c.get("created_at"))),
]
METRIC_COLUMNS: Columns = [
    ("SEQ", lambda e: e.get("seq", "")),
    ("EVENT", lambda e: e.get("event", "")),
    ("DATA", lambda e: json.dumps({k: v for k, v in e.items() if k not in ("seq", "event")})),
]


def _table(rows: list[dict[str, Any]], columns: Columns) -> str:
    cells = [[name for name, _ in columns]] + [[str(get(row)) for _, get in columns] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in cells
    )


def _details(data: dict[str, Any]) -> str:
    width = max(len(key) for key in data)
    lines = []
    for key, value in data.items():
        if value is None:
            continue
        text = json.dumps(value) if isinstance(value, dict | list) else str(value)
        lines.append(f"{key.ljust(width)}  {text}")
    return "\n".join(lines)


def _api(args: argparse.Namespace) -> TuneAPI:
    return TuneAPI(HTTPClient(args.api_key, args.base_url))


def _models_ls(args: argparse.Namespace) -> tuple[Any, str]:
    models = _api(args).list_models()
    return models, _table(models, MODEL_COLUMNS)


def _estimate(args: argparse.Namespace) -> tuple[Any, str]:
    spec = {
        "train_tokens": args.train_tokens,
        "prompt_tokens": args.prompt_tokens,
        "sample_tokens": args.sample_tokens,
        "max_train_seconds": args.max_train_seconds,
    }
    data = _api(args).estimate(args.model, **{k: v for k, v in spec.items() if v is not None})
    shown = {k: v for k, v in data.items() if k != "model"}
    return data, _details(shown)


def _runs_ls(args: argparse.Namespace) -> tuple[Any, str]:
    page = _api(args).list_runs(limit=args.limit, cursor=args.cursor, project=args.project)
    runs = [run.data for run in page["runs"]]
    text = _table(runs, RUN_COLUMNS)
    if page.get("next_cursor"):
        text += f"\n\nMore: feyn tune runs ls --cursor {page['next_cursor']}"
    return {**page, "runs": runs}, text


def _runs_get(args: argparse.Namespace) -> tuple[Any, str]:
    data = _api(args).get_run(args.run_id).data
    return data, _details(data)


def _runs_create(args: argparse.Namespace) -> tuple[Any, str]:
    data = (
        _api(args)
        .create_run(
            args.model,
            args.budget,
            lora_rank=args.rank,
            idle_timeout_s=args.idle_timeout,
            max_lifetime_s=args.max_lifetime,
            idempotency_key=args.idempotency_key,
            project=args.project,
        )
        .data
    )
    return data, _details(data)


def _runs_stop(args: argparse.Namespace) -> tuple[Any, str]:
    data = _api(args).stop_run(args.run_id).data
    return data, f"{data['id']}  {data.get('status')}"


def _runs_metrics(args: argparse.Namespace) -> tuple[Any, str]:
    events = list(_api(args).get_run(args.run_id).metrics(after=args.after))
    if args.event:
        events = [e for e in events if e.get("event") == args.event]
    return events, _table(events, METRIC_COLUMNS)


def _checkpoints_ls(args: argparse.Namespace) -> tuple[Any, str]:
    checkpoints = _api(args).list_checkpoints(run_id=args.run, project=args.project)
    return checkpoints, _table(checkpoints, CHECKPOINT_COLUMNS)


def _checkpoints_download(args: argparse.Namespace) -> tuple[Any, str]:
    paths = _api(args).download_checkpoint(args.run_id, args.checkpoint_id, args.output)
    return [str(path) for path in paths], "\n".join(f"saved {path}" for path in paths)


def _mcp(args: argparse.Namespace) -> None:
    from feyn.mcp import main as run_mcp  # needs the optional `mcp` extra

    run_mcp()


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print the raw API response as JSON")
    common.add_argument("--api-key", help="API key (default: $FEYN_API_KEY)")
    common.add_argument("--base-url", help="API URL (default: $FEYN_BASE_URL or https://api.feyn.ai)")

    parser = argparse.ArgumentParser(prog="feyn", description="Feyn command line.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("mcp", help="run the Feyn MCP server over stdio").set_defaults(func=_mcp)

    tune = commands.add_parser("tune", help="train LoRA adapters").add_subparsers(
        dest="tune_command", required=True, metavar="COMMAND"
    )
    models = tune.add_parser("models", help="models you can train").add_subparsers(
        dest="models_command", required=True, metavar="COMMAND"
    )
    models.add_parser("ls", parents=[common], help="list models and prices").set_defaults(func=_models_ls)

    estimate = tune.add_parser("estimate", parents=[common], help="price a job before you run it")
    estimate.add_argument("model")
    estimate.add_argument("--train-tokens", type=int)
    estimate.add_argument("--prompt-tokens", type=int)
    estimate.add_argument("--sample-tokens", type=int)
    estimate.add_argument("--max-train-seconds", type=float)
    estimate.set_defaults(func=_estimate)

    runs = tune.add_parser("runs", help="create, inspect and stop runs").add_subparsers(
        dest="runs_command", required=True, metavar="COMMAND"
    )
    ls = runs.add_parser("ls", parents=[common], help="list your runs, newest first")
    ls.add_argument("--limit", type=int, default=20)
    ls.add_argument("--cursor")
    ls.add_argument("--project", help="only runs in this project")
    ls.set_defaults(func=_runs_ls)

    get = runs.add_parser("get", parents=[common], help="show one run")
    get.add_argument("run_id")
    get.set_defaults(func=_runs_get)

    create = runs.add_parser("create", parents=[common], help="create a run")
    create.add_argument("model")
    create.add_argument("--rank", type=int, default=32)
    create.add_argument("--budget", type=float, help="stop the run when spend reaches this many USD")
    create.add_argument("--idle-timeout", type=int, help="stop after this many seconds without calls")
    create.add_argument("--max-lifetime", type=int, help="stop at this age in seconds")
    create.add_argument("--project", help='project the run belongs to (default "default")')
    create.add_argument("--idempotency-key", help="reuse to make retries safe")
    create.set_defaults(func=_runs_create)

    stop = runs.add_parser("stop", parents=[common], help="stop a run")
    stop.add_argument("run_id")
    stop.set_defaults(func=_runs_stop)

    metrics = runs.add_parser("metrics", parents=[common], help="show a run's metric events")
    metrics.add_argument("run_id")
    metrics.add_argument("--after", type=int, default=0, help="only events after this seq")
    metrics.add_argument("--event", help="only events of this type, e.g. eval")
    metrics.set_defaults(func=_runs_metrics)

    checkpoints = tune.add_parser("checkpoints", help="list and download saved weights").add_subparsers(
        dest="checkpoints_command", required=True, metavar="COMMAND"
    )
    cls = checkpoints.add_parser("ls", parents=[common], help="list a run's or a project's checkpoints")
    cls.add_argument("--run", help="only this run's checkpoints")
    cls.add_argument("--project", help='checkpoints in this project (default "default")')
    cls.set_defaults(func=_checkpoints_ls)
    download = checkpoints.add_parser("download", parents=[common], help="download a checkpoint's files")
    download.add_argument("run_id")
    download.add_argument("checkpoint_id", help="e.g. sampler_weights/final")
    download.add_argument("-o", "--output", default=".", help="directory to save into")
    download.set_defaults(func=_checkpoints_download)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = args.func(args)
    except FeynError as error:
        if getattr(args, "json", False):
            body = {"status": error.status, "code": error.code, "message": error.message, "hint": error.hint}
            print(json.dumps({"error": body}, indent=2))
        else:
            print(f"error: {error}", file=sys.stderr)
        return 1
    if result is not None:
        data, text = result
        print(json.dumps(data, indent=2) if args.json else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
