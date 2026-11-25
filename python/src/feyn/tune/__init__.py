"""feyn.tune: Tinker-style LoRA training on Feyn-managed GPUs.

- `ServiceClient` gives you Tinker `TrainingClient`/`SamplingClient` objects backed by a run.
- `TuneAPI` is the raw /v1/tune API (models, estimates, runs, managed jobs, metrics).
- `feyn.tune.recipes` holds ready-made training loops (needs `feyn-sdk[recipes]`).
"""

from feyn.tune._api import Run, TuneAPI
from feyn.tune.service_client import ServiceClient

__all__ = ["AdamParams", "Client", "Run", "SamplingParams", "ServiceClient", "TuneAPI", "types"]


def Client(api_key: str | None = None, base_url: str | None = None) -> TuneAPI:
    """The /v1/tune API: `feyn.tune.Client().create_run(...)`."""
    from feyn._http import HTTPClient

    return TuneAPI(HTTPClient(api_key, base_url))


def __getattr__(name: str):
    if name in ("AdamParams", "SamplingParams", "types", "Datum", "ModelInput"):
        import tinker

        return getattr(tinker, name)
    raise AttributeError(name)
