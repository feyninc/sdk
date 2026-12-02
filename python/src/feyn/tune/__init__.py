"""feyn.tune: Tinker-style LoRA training on Feyn-managed GPUs.

- `ServiceClient` gives you `TrainingClient`/`SamplingClient` objects backed by a run.
- `TuneAPI` is the raw /v1/tune API (models, estimates, runs, managed jobs, metrics).
- `feyn.tune.types` holds the Tinker data types (`Datum`, `ModelInput`, `AdamParams`, ...).
- `feyn.tune.recipes` holds renderers and ready-made training loops (needs `feyn-sdk[recipes]`).
"""

from feyn.tune import types
from feyn.tune._api import Run, TuneAPI
from feyn.tune.client import APIFuture, Connection, SamplingClient, TrainingClient
from feyn.tune.client import TinkerConnection as TinkerConnection  # feyn-sdk 0.1.0 name
from feyn.tune.service_client import ServiceClient
from feyn.tune.types import (
    AdamParams,
    Datum,
    EncodedTextChunk,
    ModelInput,
    SamplingParams,
    TensorData,
)

__all__ = [
    "APIFuture",
    "AdamParams",
    "Client",
    "Connection",
    "Datum",
    "EncodedTextChunk",
    "ModelInput",
    "Run",
    "SamplingClient",
    "SamplingParams",
    "ServiceClient",
    "TensorData",
    "TrainingClient",
    "TuneAPI",
    "types",
]


def Client(api_key: str | None = None, base_url: str | None = None) -> TuneAPI:
    """The /v1/tune API: `feyn.tune.Client().create_run(...)`."""
    from feyn._http import HTTPClient

    return TuneAPI(HTTPClient(api_key, base_url))
