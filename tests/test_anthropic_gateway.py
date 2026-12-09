"""Anthropic adapter through the whole gateway, driven by the official openai SDK."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import openai
import pytest
import respx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from gateway.main import create_app
from gateway.providers.anthropic import AnthropicProvider
from tests.anthropic_fixtures import API_KEY, BASE_URL, MODEL, error_body, message_body
from tests.conftest import SettingsFactory

USER_HI = [{"role": "user", "content": "hello"}]


@pytest.fixture
def upstream() -> Iterator[respx.Route]:
    # respx patches httpcore only; the SDK's in-process ASGITransport is unaffected.
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/messages")


@asynccontextmanager
async def running_gateway(
    make_settings: SettingsFactory, **overrides: Any
) -> AsyncIterator[tuple[openai.AsyncOpenAI, httpx.AsyncClient, FastAPI]]:
    app = create_app(make_settings(anthropic_base_url=BASE_URL, **overrides))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as raw:
            sdk = openai.AsyncOpenAI(
                base_url="http://gw/v1",
                api_key="x",
                http_client=httpx.AsyncClient(transport=transport),
                max_retries=0,
            )
            async with sdk:
                yield sdk, raw, app


@pytest.fixture
async def gw(
    make_settings: SettingsFactory,
) -> AsyncIterator[tuple[openai.AsyncOpenAI, httpx.AsyncClient]]:
    async with running_gateway(make_settings, anthropic_api_key=API_KEY) as (sdk, raw, _):
        yield sdk, raw


async def test_sdk_chat_completion_with_dropped_params_header(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    sdk, _ = gw
    upstream.respond(200, json=message_body("bonjour", stop_reason="max_tokens"))

    raw_response = await sdk.chat.completions.with_raw_response.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "answer in French"},
            {"role": "user", "content": "hello"},
        ],
        temperature=1.5,
        seed=42,
        max_tokens=20,
    )
    completion = raw_response.parse()

    assert raw_response.headers["x-gateway-dropped-params"] == "temperature,seed"
    assert completion.id == "chatcmpl-msg_01TestMessage"
    assert completion.model == MODEL
    assert completion.choices[0].message.content == "bonjour"
    assert completion.choices[0].finish_reason == "length"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 10
    assert completion.usage.completion_tokens == 4

    sent = json.loads(upstream.calls.last.request.content)
    assert sent["system"] == "answer in French"
    assert "temperature" not in sent
    assert sent["max_tokens"] == 20
    assert "seed" not in sent


async def test_no_dropped_params_header_when_nothing_dropped(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    _, raw = gw
    upstream.respond(200, json=message_body())

    response = await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert response.status_code == 200
    assert "x-gateway-dropped-params" not in response.headers


async def test_sdk_unsupported_feature_is_bad_request(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    sdk, _ = gw

    with pytest.raises(openai.BadRequestError) as exc_info:
        await sdk.chat.completions.create(
            model=MODEL,
            messages=USER_HI,
            tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
        )

    assert exc_info.value.code == "unsupported_parameter"
    assert exc_info.value.param == "tools"
    assert upstream.call_count == 0


async def test_image_content_is_bad_request(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    _, raw = gw

    response = await raw.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://x.test/a"}}],
                }
            ],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": "content part type 'image_url' is not supported for Anthropic models yet",
        "type": "invalid_request_error",
        "code": "unsupported_parameter",
        "param": "messages[0].content",
    }


async def test_429_propagates_retry_after(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    sdk, raw = gw
    upstream.respond(
        429, json=error_body("rate_limit_error", "slow down"), headers={"retry-after": "30"}
    )

    response = await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert response.json()["error"]["type"] == "rate_limit_error"
    with pytest.raises(openai.RateLimitError):
        await sdk.chat.completions.create(model=MODEL, messages=USER_HI)


async def test_529_overloaded_becomes_503(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    _, raw = gw
    upstream.respond(529, json=error_body("overloaded_error", "Overloaded"))

    response = await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert response.status_code == 503
    assert response.json()["error"] == {
        "message": "Overloaded",
        "type": "api_error",
        "code": "upstream_overloaded",
        "param": None,
    }
    assert upstream.call_count == 1


async def test_401_becomes_502_without_leaking_key(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    _, raw = gw
    upstream.respond(401, json=error_body("authentication_error", f"bad key {API_KEY}"))

    response = await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert response.status_code == 502
    assert API_KEY not in response.text
    assert response.json()["error"]["type"] == "api_error"


async def test_timeout_becomes_504(
    gw: tuple[openai.AsyncOpenAI, httpx.AsyncClient], upstream: respx.Route
) -> None:
    _, raw = gw
    upstream.side_effect = httpx.ReadTimeout("timed out")

    response = await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"


async def test_claude_routes_to_anthropic_when_key_set(make_settings: SettingsFactory) -> None:
    async with running_gateway(make_settings, anthropic_api_key=API_KEY) as (_, _, app):
        assert isinstance(app.state.registry.resolve("claude-opus-5-5"), AnthropicProvider)


async def test_claude_is_model_not_found_without_key(
    make_settings: SettingsFactory, upstream: respx.Route
) -> None:
    async with running_gateway(make_settings) as (sdk, _, _):
        with pytest.raises(openai.NotFoundError) as exc_info:
            await sdk.chat.completions.create(model=MODEL, messages=USER_HI)

    assert exc_info.value.code == "model_not_found"
    assert upstream.call_count == 0


async def test_default_max_tokens_from_settings(
    make_settings: SettingsFactory, upstream: respx.Route
) -> None:
    upstream.respond(200, json=message_body())

    async with running_gateway(
        make_settings, anthropic_api_key=API_KEY, anthropic_default_max_tokens=333
    ) as (_, raw, _):
        await raw.post("/v1/chat/completions", json={"model": MODEL, "messages": USER_HI})

    assert json.loads(upstream.calls.last.request.content)["max_tokens"] == 333
