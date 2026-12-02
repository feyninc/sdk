from collections.abc import Callable
from typing import Any, Never

import httpx
import pytest

from feyn import FeynError
from feyn._http import DEFAULT_BASE_URL, HTTPClient
from feyn.tune.client import _error


def client(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]) -> HTTPClient:
    original = httpx.Client.__init__

    def init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", init)
    return HTTPClient("fn_test", "https://api.example/")


def test_default_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEYN_BASE_URL", raising=False)
    assert HTTPClient("fn_test").base_url == DEFAULT_BASE_URL == "https://api.feyn.ai"


def test_sends_key_and_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    http = client(monkeypatch, lambda r: seen.append(r) or httpx.Response(200, json={"ok": True}))
    assert http.request("GET", "/v1/tune/models") == {"ok": True}
    assert seen[0].headers["authorization"] == "Bearer fn_test"
    assert seen[0].headers["user-agent"].startswith("feyn-python/")


def test_empty_success_body_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    assert client(monkeypatch, lambda r: httpx.Response(204)).request("POST", "/x") is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            httpx.Response(
                402, json={"error": {"message": "no credits", "code": "credits_exhausted", "hint": "top up"}}
            ),
            (402, "no credits", "credits_exhausted", "top up"),
        ),
        (
            httpx.Response(401, json={"error": {"message": "bad key", "type": "auth_error"}}),
            (401, "bad key", "auth_error", None),
        ),
        (httpx.Response(502, text="<html>bad gateway</html>"), (502, "<html>bad gateway</html>", None, None)),
    ],
)
def test_api_errors(
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
    expected: tuple[int, str, str | None, str | None],
) -> None:
    with pytest.raises(FeynError) as caught:
        client(monkeypatch, lambda r: response).request("GET", "/x")
    error = caught.value
    assert (error.status, error.message, error.code, error.hint) == expected


def test_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(request: httpx.Request) -> Never:
        raise httpx.ConnectError("refused")

    with pytest.raises(FeynError) as caught:
        client(monkeypatch, fail).request("GET", "/x")
    assert (caught.value.status, caught.value.code) == (0, "network_error")


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEYN_API_KEY", raising=False)
    with pytest.raises(FeynError) as caught:
        HTTPClient()
    assert caught.value.code == "missing_api_key"


def test_error_message_includes_hint() -> None:
    assert str(FeynError(400, "bad", "x", "do this")) == "bad (do this)"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            {"error": "invalid_request", "message": "model_seq_id is required"},
            ("model_seq_id is required", "invalid_request"),
        ),
        ({"error": {"message": "rank too high", "code": "bad_rank"}}, ("rank too high", "bad_rank")),
        ({"detail": "session not found"}, ("session not found", "training_error")),
    ],
)
def test_training_errors(body: dict[str, Any], expected: tuple[str, str]) -> None:
    error = _error(httpx.Response(400, json=body))
    assert (error.message, error.code) == expected
