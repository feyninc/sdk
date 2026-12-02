import os
from typing import Any

import httpx

from feyn._version import __version__

DEFAULT_BASE_URL = "https://api.feyn.ai"


class FeynError(Exception):
    """An API error. `code` is stable; `hint` says what to do about it."""

    def __init__(self, status: int, message: str, code: str | None = None, hint: str | None = None) -> None:
        super().__init__(f"{message} ({hint})" if hint else message)
        self.status = status
        self.message = message
        self.code = code
        self.hint = hint


def resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("FEYN_API_KEY")
    if not key:
        raise FeynError(401, "No Feyn API key.", "missing_api_key", "Set FEYN_API_KEY or pass api_key=.")
    return key


def resolve_base_url(base_url: str | None) -> str:
    return (base_url or os.environ.get("FEYN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


class HTTPClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: float = 60) -> None:
        self.api_key = resolve_api_key(api_key)
        self.base_url = resolve_base_url(base_url)
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": f"feyn-python/{__version__}",
            },
        )

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise FeynError(0, f"Could not reach {self.base_url}: {error}", "network_error") from error
        if response.is_success:
            return response.json() if response.content else None
        try:
            detail = response.json().get("error", {})
        except ValueError:
            detail = {"message": response.text[:500]}
        raise FeynError(
            response.status_code,
            detail.get("message") or response.reason_phrase,
            detail.get("code") or detail.get("type"),
            detail.get("hint"),
        )

    def close(self) -> None:
        self._http.close()
