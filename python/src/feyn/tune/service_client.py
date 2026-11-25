import os
from typing import Any, Self

from feyn._http import FeynError, HTTPClient
from feyn.tune._api import Run, TuneAPI


def _print_progress(run: Run) -> None:
    print(f"[feyn.tune] {run.id}: {run.status} ({run.data.get('stage')})", flush=True)


class ServiceClient:
    """Tinker-style entry point backed by Feyn runs.

    Each base model you train or sample gets its own run (a rented GPU box). Clients
    returned here are the `tinker` SDK's own `TrainingClient` and `SamplingClient`, so
    `forward_backward`, `optim_step`, `sample` and `save_weights_*` behave exactly as
    in Tinker and tinker-cookbook code runs unchanged.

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
                    "Pass budget_usd= (or set FEYN_TUNE_BUDGET_USD); the box stops when spend reaches it.",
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
    ) -> Any:
        run = self.run_for(base_model, rank, budget_usd)
        return run.tinker().create_lora_training_client(base_model=base_model, rank=rank, **kwargs)

    def create_sampling_client(
        self, base_model: str, model_path: str | None = None, *, rank: int = 32, **kwargs: Any
    ) -> Any:
        run = self.run_for(base_model, rank)
        if model_path is None:
            return run.tinker().create_sampling_client(base_model=base_model, **kwargs)
        return run.tinker().create_sampling_client(model_path=model_path, **kwargs)

    def create_rest_client(self, base_model: str) -> Any:
        return self.run_for(base_model).tinker().create_rest_client()

    def close(self) -> None:
        """Stop every run this client started. Save adapters first."""
        for run in self.runs.values():
            if run.refresh().status not in ("stopped", "failed"):
                run.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
