"""MCP server for feyn.tune: `feyn mcp` (stdio). Every tool is one /v1/tune API call."""

import uuid
from typing import Any

from mcp.server.mcpserver import MCPServer

from feyn._http import FeynError, HTTPClient
from feyn.tune._api import TuneAPI

INSTRUCTIONS = """Train LoRA adapters on open-weight models with Feyn.

Flow: tune_list_models -> tune_estimate -> tune_start_job (with budget_usd) ->
poll tune_get_run every few minutes -> read tune_get_metrics (held-out NLL at step 0
and every eval_every steps) -> the run stops itself when the job finishes.
A run can take up to about 12 minutes to become ready. It stops when spend reaches budget_usd."""

server = MCPServer("feyn", instructions=INSTRUCTIONS)
_api: TuneAPI | None = None


def api() -> TuneAPI:
    global _api
    if _api is None:
        _api = TuneAPI(HTTPClient())
    return _api


def _error(error: FeynError) -> dict[str, Any]:
    return {
        "error": {"status": error.status, "code": error.code, "reason": error.message, "hint": error.hint}
    }


@server.tool()
def tune_list_models() -> dict[str, Any]:
    """Models you can train, with GPU type, $/hour, boot time and max sequence length."""
    try:
        return {"models": api().list_models()}
    except FeynError as error:
        return _error(error)


@server.tool()
def tune_estimate(
    base_model: str,
    train_tokens: int | None = None,
    max_train_seconds: float | None = None,
) -> dict[str, Any]:
    """Estimate minutes and dollars for a job before spending anything.

    Example: tune_estimate(base_model="Qwen/Qwen3.5-9B", max_train_seconds=1200)
    """
    try:
        return api().estimate(base_model, train_tokens=train_tokens, max_train_seconds=max_train_seconds)
    except FeynError as error:
        return _error(error)


@server.tool()
def tune_start_job(
    base_model: str,
    budget_usd: float,
    dataset_url: str | None = None,
    recipe: str = "sft",
    lora_rank: int = 32,
    batch_size: int = 8,
    max_steps: int | None = None,
    max_train_seconds: float | None = None,
    learning_rate: float | None = None,
    max_length: int = 16384,
    train_on: str = "last_assistant",
    heldout_fraction: float = 0.03,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start a managed LoRA SFT job on a dedicated GPU. Spends money, up to budget_usd.

    recipe="sft" trains on dataset_url: a JSONL file, one {"messages": [{"role", "content"}...]}
    per line, each ending with an assistant turn. recipe="swe_smith" uses SWE-smith
    agent trajectories and needs no dataset. Reuse the returned idempotency_key when
    retrying so a retry never starts a second paid job.

    Example: tune_start_job(base_model="Qwen/Qwen3.5-9B", budget_usd=5,
    dataset_url="https://.../chats.jsonl", max_train_seconds=1200)
    """
    job = {
        "recipe": recipe,
        "dataset_url": dataset_url,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "max_train_seconds": max_train_seconds,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "train_on": train_on,
        "heldout_fraction": heldout_fraction,
    }
    key = idempotency_key or str(uuid.uuid4())
    try:
        run = api().create_run(
            base_model,
            budget_usd,
            lora_rank=lora_rank,
            job={k: v for k, v in job.items() if v is not None},
            idempotency_key=key,
        )
        return {**run.data, "idempotency_key": key}
    except FeynError as error:
        return {**_error(error), "idempotency_key": key}


@server.tool()
def tune_get_run(run_id: str) -> dict[str, Any]:
    """Status, boot stage, spend so far and job progress for one run."""
    try:
        return api().get_run(run_id).data
    except FeynError as error:
        return _error(error)


@server.tool()
def tune_list_runs(limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
    """Your workspace's runs, newest first. Pass `next` back as cursor for the next page."""
    try:
        page = api().list_runs(limit, cursor)
        return {"runs": [run.data for run in page["runs"]], "next": page.get("next")}
    except FeynError as error:
        return _error(error)


@server.tool()
def tune_get_metrics(run_id: str, after: int = 0, limit: int = 200) -> dict[str, Any]:
    """A page of job events after sequence number `after`: config, train (step, nll, tok/s),
    heldout (step, nll), sample, saved, done, error. Pass `next` back as after."""
    try:
        return api()._http.request(
            "GET", f"/v1/tune/runs/{run_id}/metrics", params={"after": after, "limit": limit}
        )
    except FeynError as error:
        return _error(error)


@server.tool()
def tune_stop_run(run_id: str) -> dict[str, Any]:
    """Stop a run now. Adapters not yet saved are lost."""
    try:
        return api().stop_run(run_id).data
    except FeynError as error:
        return _error(error)


def main() -> None:
    server.run("stdio")
