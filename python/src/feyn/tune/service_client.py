import os
from typing import Any, Self

from feyn._http import FeynError, HTTPClient
from feyn.tune._api import Run, TuneAPI
from feyn.tune.client import SamplingClient, TrainingClient


def _print_progress(run: Run) -> None:
    print(f"[feyn.tune] {run.id}: {run.status} ({run.data.get('stage')})", flush=True)


class ServiceClient:
    """Tinker-style entry point backed by Feyn runs.

    Each base model you train or sample gets its own run (a dedicated GPU). The
    `TrainingClient` and `SamplingClient` returned here have Tinker's methods
    (`forward_backward`, `optim_step`, `sample`, `save_weights_for_sampler`, ...), each
    returning a future, and speak the Tinker protocol to the run.

        svc = feyn.tune.ServiceClient(budget_usd=10)
        tc = svc.create_lora_training_client("Qwen/Qwen3.5-9B", rank=32)
        tc.forward_backward(batch, loss_fn="cross_entropy").result()
        tc.optim_step(feyn.tune.AdamParams(learning_rate=1e-4)).result()
        svc.close()
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        budget_usd: float | None = None,
        idle_timeout_s: int | None = None,
        max_lifetime_s: int | None = None,
        quiet: bool = False,
    ):
        self.api = TuneAPI(HTTPClient(api_key, base_url))
        budget = budget_usd if budget_usd is not None else os.environ.get("FEYN_TUNE_BUDGET_USD")
        self.budget_usd = float(budget) if budget is not None else None
        self.idle_timeout_s = idle_timeout_s
        self.max_lifetime_s = max_lifetime_s
        self._progress = None if quiet else _print_progress
        self.runs: dict[str, Run] = {}

    def run_for(self, base_model: str, rank: int = 32, budget_usd: float | None = None) -> Run:
        """The ready run serving `base_model`, creating and waiting for one if needed."""
        run = self.runs.get(base_model)
        if run is None or run.refresh().status in ("stopped", "failed"):
            budget = budget_usd if budget_usd is not None else self.budget_usd
            if budget is None:
                raise FeynError(
                    400,
                    "A run needs a budget.",
                    "budget_required",
                    "Pass budget_usd= (or set FEYN_TUNE_BUDGET_USD); the run stops when spend reaches it.",
                )
            run = self.api.create_run(
                base_model,
                budget,
                lora_rank=rank,
                idle_timeout_s=self.idle_timeout_s,
                max_lifetime_s=self.max_lifetime_s,
            )
            self.runs[base_model] = run
        elif run.lora_rank != rank:
            raise FeynError(
                409,
                f"Run {run.id} serves rank {run.lora_rank}, not {rank}.",
                "rank_mismatch",
                "Use one rank per base model per ServiceClient, or stop the run first.",
            )
        return run.wait_ready(on_progress=self._progress)

    def create_lora_training_client(
        self, base_model: str, rank: int = 32, *, budget_usd: float | None = None, **kwargs: Any
    ) -> TrainingClient:
        run = self.run_for(base_model, rank, budget_usd)
        return run.connection().create_lora_training_client(base_model, rank, **kwargs)

    def create_sampling_client(
        self, base_model: str, model_path: str | None = None, *, rank: int = 32
    ) -> SamplingClient:
        """A sampler for `base_model`, or for saved adapter weights at `model_path`."""
        connection = self.run_for(base_model, rank).connection()
        if model_path is None:
            return connection.create_sampling_client(base_model=base_model)
        return connection.create_sampling_client(model_path=model_path)

    def close(self) -> None:
        """Stop every run this client started. Save adapters first."""
        for run in self.runs.values():
            if run._connection is not None:
                run._connection.close()
            if run.refresh().status not in ("stopped", "failed"):
                run.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
