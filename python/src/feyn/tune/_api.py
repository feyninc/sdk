import hashlib
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from feyn._http import FeynError, HTTPClient

if TYPE_CHECKING:
    from feyn.tune.client import Connection

TERMINAL = ("stopped", "failed")


class Run:
    """A training run: one LoRA adapter on one base model, served through the Tinker API.

    Fields mirror `GET /v1/tune/runs/{id}`; call `refresh()` to update them.
    """

    def __init__(self, api: "TuneAPI", data: dict[str, Any]) -> None:
        self._api = api
        self._connection: Any = None
        self.data = data

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["data"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def training_url(self) -> str:
        """The run's training-server URL (Tinker-compatible API)."""
        data = self.__dict__["data"]
        return data.get("training_url") or data["tinker_base_url"]

    def __repr__(self) -> str:
        return f"Run(id={self.id!r}, status={self.status!r}, stage={self.data.get('stage')!r})"

    def refresh(self) -> "Run":
        self.data = self._api._get_run_data(self.id)
        return self

    def wait_ready(
        self,
        timeout: float = 45 * 60,
        poll: float = 10,
        on_progress: Callable[["Run"], None] | None = None,
    ) -> "Run":
        """Block until the run serves the Tinker API."""
        deadline = time.monotonic() + timeout
        last_stage = None
        while True:
            self.refresh()
            if self.data.get("stage") != last_stage:
                last_stage = self.data.get("stage")
                if on_progress:
                    on_progress(self)
            if self.status == "ready":
                return self
            if self.status in TERMINAL:
                raise FeynError(
                    409,
                    f"Run {self.id} is {self.status}: {self.data.get('error') or self.data.get('stop_reason')}",
                    "run_not_ready",
                    "Create a new run.",
                )
            if time.monotonic() > deadline:
                raise FeynError(408, f"Run {self.id} not ready after {timeout:.0f} s.", "boot_timeout")
            time.sleep(poll)

    def wait(self, poll: float = 30, on_progress: Callable[["Run"], None] | None = None) -> "Run":
        """Block until the run stops (managed jobs stop themselves when done)."""
        while self.refresh().status not in TERMINAL:
            if on_progress:
                on_progress(self)
            time.sleep(poll)
        return self

    def metrics(self, after: int = 0, limit: int = 500) -> Iterator[dict[str, Any]]:
        """Every metric event after `after`, paging through the API."""
        while True:
            page = self._api._http.request(
                "GET", f"/v1/tune/runs/{self.id}/metrics", params={"after": after, "limit": limit}
            )
            yield from page["items"]
            if not page.get("next"):
                return
            after = page["next"]

    def log_metrics(self, events: list[dict[str, Any]]) -> int:
        """Report metric events for this run; they show up in `metrics()` and the API."""
        page = self._api._http.request(
            "POST", f"/v1/tune/runs/{self.id}/metrics", json={"items": list(events)}
        )
        return page["last_seq"]

    def stop(self) -> "Run":
        """Stop the run now. Unsaved adapters are lost."""
        self.data = self._api._http.request("POST", f"/v1/tune/runs/{self.id}/stop")
        return self

    def connection(self) -> "Connection":
        """The training-server session for this run."""
        if self._connection is None:
            from feyn.tune.client import Connection

            self._connection = Connection(self.training_url, self._api._http.api_key)
        return self._connection


class TuneAPI:
    """The /v1/tune HTTP API. `feyn.tune.ServiceClient` and the CLI sit on top."""

    def __init__(self, http: HTTPClient) -> None:
        self._http = http

    def list_models(self) -> list[dict[str, Any]]:
        return self._http.request("GET", "/v1/tune/models")["models"]

    def estimate(self, base_model: str, **spec: Any) -> dict[str, Any]:
        return self._http.request("POST", "/v1/tune/estimate", json={"base_model": base_model, **spec})

    def create_run(
        self,
        base_model: str,
        budget_usd: float | None = None,
        lora_rank: int = 32,
        idle_timeout_s: int | None = None,
        max_lifetime_s: int | None = None,
        job: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        project: str | None = None,
    ) -> Run:
        """Create a run. It joins `project`, or the workspace's "default" project."""
        body: dict[str, Any] = {"base_model": base_model, "lora_rank": lora_rank}
        for name, value in (
            ("project", project),
            ("budget_usd", budget_usd),
            ("idle_timeout_s", idle_timeout_s),
            ("max_lifetime_s", max_lifetime_s),
            ("job", job),
        ):
            if value is not None:
                body[name] = value
        key = idempotency_key or str(uuid.uuid4())
        data = self._http.request("POST", "/v1/tune/runs", json=body, headers={"Idempotency-Key": key})
        return Run(self, data)

    def get_run(self, run_id: str) -> Run:
        return Run(self, self._get_run_data(run_id))

    def _get_run_data(self, run_id: str) -> dict[str, Any]:
        return self._http.request("GET", f"/v1/tune/runs/{run_id}")

    def list_runs(
        self, limit: int = 20, cursor: str | None = None, project: str | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        if project:
            params["project"] = project
        page = self._http.request("GET", "/v1/tune/runs", params=params)
        page["runs"] = [Run(self, item) for item in page["runs"]]
        return page

    def stop_run(self, run_id: str) -> Run:
        return Run(self, self._http.request("POST", f"/v1/tune/runs/{run_id}/stop"))

    def list_checkpoints(self, run_id: str | None = None, project: str | None = None) -> list[dict[str, Any]]:
        """Saved adapters and training state, for one run or for a project (default "default")."""
        if run_id:
            return self._http.request("GET", f"/v1/tune/runs/{run_id}/checkpoints")["checkpoints"]
        params = {"project": project} if project else None
        return self._http.request("GET", "/v1/tune/checkpoints", params=params)["checkpoints"]

    def checkpoint_links(self, run_id: str, checkpoint_id: str) -> dict[str, Any]:
        """Signed download links for a checkpoint's files. They expire after an hour."""
        return self._http.request("POST", f"/v1/tune/runs/{run_id}/checkpoints/{checkpoint_id}/download")

    def download_checkpoint(self, run_id: str, checkpoint_id: str, dest: str | Path = ".") -> list[Path]:
        """Download a checkpoint's files into `dest` and check their SHA-256."""
        links = self.checkpoint_links(run_id, checkpoint_id)
        directory = Path(dest)
        directory.mkdir(parents=True, exist_ok=True)
        saved = []
        with httpx.Client(timeout=httpx.Timeout(60.0, read=600.0)) as client:
            for file in links["files"]:
                target = directory / Path(file["name"]).name
                digest = hashlib.sha256()
                with client.stream("GET", file["url"]) as response:
                    if response.status_code != 200:
                        raise FeynError(response.status_code, f"download of {file['name']} failed")
                    with target.open("wb") as handle:
                        for chunk in response.iter_bytes(1 << 20):
                            digest.update(chunk)
                            handle.write(chunk)
                if file.get("sha256") and digest.hexdigest() != file["sha256"]:
                    target.unlink()
                    raise FeynError(502, f"{file['name']} failed its checksum", hint="Retry the download.")
                saved.append(target)
        return saved
