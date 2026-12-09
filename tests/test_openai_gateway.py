"""OpenAI adapter through the whole gateway: routing, status mapping, headers."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import respx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from gateway import main
from gateway.main import create_app
from gateway.providers.openai import OpenAIProvider
from tests.conftest import SettingsFactory
from tests.openai_fixtures import API_KEY, BASE_URL, completion_body, error_body

CHAT = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def upstream() -> Iterator[respx.Route]:
    # respx patches httpcore only, so the in-process ASGITransport below is unaffected.
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/chat/completions")


@asynccontextmanager
async def running_gateway(
    make_settings: SettingsFactory, **overrides: Any
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    app = create_app(make_settings(openai_base_url=BASE_URL, **overrides))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            yield client, app


@pytest.fixture
async def gw(make_settings: SettingsFactory) -> AsyncIterator[httpx.AsyncClient]:
    async with running_gateway(make_settings, openai_api_key=API_KEY) as (client, _):
        yield client


async def test_success_passthrough(gw: httpx.AsyncClient, upstream: respx.Route) -> None:
    upstream.respond(200, json=completion_body("hello from openai"))

    response = await gw.post("/v1/chat/completions", json={**CHAT, "seed": 1, "logprobs": True})

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "chatcmpl-upstream123"
    assert body["choices"][0]["message"]["content"] == "hello from openai"
    assert body["system_fingerprint"] == "fp_test"
    assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
    sent = upstream.calls.last.request
    assert sent.headers["authorization"] == f"Bearer {API_KEY}"
    assert b'"seed":1' in sent.content
    assert b'"logprobs":true' in sent.content


async def test_429_propagates_retry_after(gw: httpx.AsyncClient, upstream: respx.Route) -> None:
    upstream.respond(
        429,
        json=error_body("Rate limit reached", "requests", "rate_limit_exceeded"),
        headers={"Retry-After": "20"},
    )

    response = await gw.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "20"
    assert response.json()["error"] == {
        "message": "Rate limit reached",
        "type": "rate_limit_error",
        "code": "rate_limit_exceeded",
        "param": None,
    }
    assert upstream.call_count == 1


async def test_500_becomes_502(gw: httpx.AsyncClient, upstream: respx.Route) -> None:
    upstream.respond(500, json=error_body("The server had an error", "server_error"))

    response = await gw.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"
    assert response.json()["error"]["message"] == "The server had an error"
    assert upstream.call_count == 1


async def test_401_becomes_502_without_leaking_key(
    gw: httpx.AsyncClient, upstream: respx.Route
) -> None:
    upstream.respond(401, json=error_body(f"Incorrect API key provided: {API_KEY[:10]}***"))

    response = await gw.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 502
    assert API_KEY[:10] not in response.text
    assert response.json()["error"]["code"] == "upstream_error"


async def test_upstream_404_passes_through_with_code(
    gw: httpx.AsyncClient, upstream: respx.Route
) -> None:
    upstream.respond(
        404, json=error_body("The model `gpt-nope` does not exist", code="model_not_found")
    )

    response = await gw.post("/v1/chat/completions", json={**CHAT, "model": "gpt-nope"})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


async def test_read_timeout_becomes_504(gw: httpx.AsyncClient, upstream: respx.Route) -> None:
    upstream.side_effect = httpx.ReadTimeout("timed out")

    response = await gw.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"


async def test_connect_error_becomes_502(gw: httpx.AsyncClient, upstream: respx.Route) -> None:
    upstream.side_effect = httpx.ConnectError("connection refused")

    response = await gw.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"


@pytest.mark.parametrize("model", ["gpt-4o-mini", "o1-preview", "o3-mini", "chatgpt-4o-latest"])
async def test_openai_models_route_to_openai_when_key_set(
    make_settings: SettingsFactory, model: str
) -> None:
    async with running_gateway(make_settings, openai_api_key=API_KEY) as (_, app):
        assert isinstance(app.state.registry.resolve(model), OpenAIProvider)


async def test_gpt_is_model_not_found_without_key(
    make_settings: SettingsFactory, upstream: respx.Route
) -> None:
    async with running_gateway(make_settings) as (client, _):
        response = await client.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert upstream.call_count == 0


async def test_shared_client_has_connection_limits(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def recording_client(**kwargs: Any) -> httpx.AsyncClient:
        created.append(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(main.httpx, "AsyncClient", recording_client)

    async with running_gateway(make_settings, openai_api_key=API_KEY):
        pass

    # httpx is patched module-wide, so drop the test's own ASGI client.
    [kwargs] = [k for k in created if "transport" not in k]
    assert kwargs["limits"] == httpx.Limits(max_connections=100, max_keepalive_connections=20)
