"""Streaming through the whole gateway: SSE framing, the openai SDK, errors, disconnects."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import suppress
from typing import Any

import anyio
import httpx
import openai
import pytest
import respx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from gateway.api.sse import SSEResponse
from gateway.main import create_app
from gateway.providers.base import ChunkStream
from gateway.providers.fake import FakeProvider
from tests import anthropic_fixtures as ant
from tests import openai_fixtures as oai
from tests.conftest import SettingsFactory
from tests.sse_helpers import (
    TrackingStream,
    anthropic_error,
    anthropic_parts,
    openai_parts,
    parse_gateway_sse,
    sse_response,
    text_only_events,
)

USER_HI = [{"role": "user", "content": "hello there"}]


@pytest.fixture
def openai_upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=oai.BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/chat/completions")


@pytest.fixture
def anthropic_upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=ant.BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/messages")


@pytest.fixture
async def app(make_settings: SettingsFactory) -> AsyncIterator[FastAPI]:
    app = create_app(
        make_settings(
            openai_api_key=oai.API_KEY,
            openai_base_url=oai.BASE_URL,
            anthropic_api_key=ant.API_KEY,
            anthropic_base_url=ant.BASE_URL,
        )
    )
    async with LifespanManager(app):
        app.state.registry.register("midfail", FakeProvider(fail_mode="midstream"))
        app.state.registry.register("limited", FakeProvider(fail_mode="429"))
        yield app


@pytest.fixture
async def raw(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gw"
    ) as client:
        yield client


@pytest.fixture
async def sdk(app: FastAPI) -> AsyncIterator[openai.AsyncOpenAI]:
    client = openai.AsyncOpenAI(
        base_url="http://gw/v1",
        api_key="x",
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
        max_retries=0,
    )
    async with client:
        yield client


async def sdk_stream(sdk: openai.AsyncOpenAI, model: str, **params: Any) -> list[Any]:
    stream = await sdk.chat.completions.create(model=model, messages=USER_HI, stream=True, **params)
    return [chunk async for chunk in stream]


def joined(chunks: list[Any]) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


# --- openai SDK end to end ---------------------------------------------------------------


async def test_sdk_stream_fake(sdk: openai.AsyncOpenAI) -> None:
    chunks = await sdk_stream(sdk, "fake-echo")

    assert joined(chunks) == "echo: hello there"
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert all(c.object == "chat.completion.chunk" for c in chunks)
    assert all(c.usage is None for c in chunks)  # include_usage not requested


async def test_sdk_stream_openai(sdk: openai.AsyncOpenAI, openai_upstream: respx.Route) -> None:
    openai_upstream.mock(return_value=sse_response(TrackingStream(openai_parts("Hi", " you"))))

    chunks = await sdk_stream(sdk, "gpt-4o-mini")

    assert joined(chunks) == "Hi you"
    assert all(c.usage is None for c in chunks)  # upstream sent usage; gateway held it back


async def test_sdk_stream_anthropic(
    sdk: openai.AsyncOpenAI, anthropic_upstream: respx.Route
) -> None:
    parts = anthropic_parts(text_only_events("Bon", "jour"))
    anthropic_upstream.mock(return_value=sse_response(TrackingStream(parts)))

    chunks = await sdk_stream(sdk, ant.MODEL)

    assert joined(chunks) == "Bonjour"
    assert chunks[0].id == "chatcmpl-msg_01Stream"
    assert chunks[-1].choices[0].finish_reason == "stop"


@pytest.mark.parametrize("model", ["fake-echo", "gpt-4o-mini", ant.MODEL])
async def test_sdk_include_usage(
    sdk: openai.AsyncOpenAI,
    openai_upstream: respx.Route,
    anthropic_upstream: respx.Route,
    model: str,
) -> None:
    openai_upstream.mock(return_value=sse_response(TrackingStream(openai_parts("x"))))
    anthropic_upstream.mock(
        return_value=sse_response(TrackingStream(anthropic_parts(text_only_events("x"))))
    )

    chunks = await sdk_stream(sdk, model, stream_options={"include_usage": True})

    last = chunks[-1]
    assert last.choices == []
    assert last.usage is not None
    assert last.usage.total_tokens == last.usage.prompt_tokens + last.usage.completion_tokens
    assert all(c.usage is None for c in chunks[:-1])


async def test_sdk_pre_stream_rate_limit_is_http_error(sdk: openai.AsyncOpenAI) -> None:
    with pytest.raises(openai.RateLimitError):
        await sdk_stream(sdk, "limited-1")


async def test_sdk_pre_stream_anthropic_529_is_503(
    sdk: openai.AsyncOpenAI, anthropic_upstream: respx.Route
) -> None:
    anthropic_upstream.respond(529, json=ant.error_body("overloaded_error", "Overloaded"))

    with pytest.raises(openai.InternalServerError) as exc_info:
        await sdk_stream(sdk, ant.MODEL)

    assert exc_info.value.status_code == 503


async def test_sdk_mid_stream_error_raises_api_error(sdk: openai.AsyncOpenAI) -> None:
    stream = await sdk.chat.completions.create(model="midfail-1", messages=USER_HI, stream=True)
    received = []

    with pytest.raises(openai.APIError, match="mid-stream"):
        async for chunk in stream:
            received.append(chunk)

    assert joined(received) == "echo: hello "


async def test_sdk_unsupported_feature_with_stream_is_bad_request(
    sdk: openai.AsyncOpenAI, anthropic_upstream: respx.Route
) -> None:
    with pytest.raises(openai.BadRequestError):
        await sdk_stream(sdk, ant.MODEL, n=2)

    assert anthropic_upstream.call_count == 0


# --- wire format -------------------------------------------------------------------------


async def test_sse_framing_and_headers(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions",
        json={"model": "fake-echo", "messages": USER_HI, "stream": True},
        headers={"x-request-id": "req-stream-1"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-request-id"] == "req-stream-1"
    assert "x-gateway-dropped-params" not in response.headers
    payloads = parse_gateway_sse(response.text)
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == (
        "echo: hello there"
    )


async def test_usage_chunk_only_when_requested(raw: httpx.AsyncClient) -> None:
    async def payloads(stream_options: dict[str, bool] | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"model": "fake-echo", "messages": USER_HI, "stream": True}
        if stream_options is not None:
            body["stream_options"] = stream_options
        response = await raw.post("/v1/chat/completions", json=body)
        return [json.loads(p) for p in parse_gateway_sse(response.text)[:-1]]

    for options in (None, {"include_usage": False}):
        assert not any("usage" in c for c in await payloads(options))

    with_usage = await payloads({"include_usage": True})
    assert with_usage[-1]["choices"] == []
    assert set(with_usage[-1]["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}


async def test_dropped_params_header_on_stream(
    raw: httpx.AsyncClient, anthropic_upstream: respx.Route
) -> None:
    anthropic_upstream.mock(
        return_value=sse_response(TrackingStream(anthropic_parts(text_only_events("x"))))
    )

    response = await raw.post(
        "/v1/chat/completions",
        json={"model": ant.MODEL, "messages": USER_HI, "stream": True, "seed": 1, "top_p": 0.5},
    )

    assert response.status_code == 200
    assert response.headers["x-gateway-dropped-params"] == "top_p,seed"


async def test_mid_stream_error_event_without_done(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions", json={"model": "midfail-1", "messages": USER_HI, "stream": True}
    )

    assert response.status_code == 200  # headers were already sent
    payloads = parse_gateway_sse(response.text)
    assert "[DONE]" not in payloads
    assert json.loads(payloads[-1]) == {
        "error": {
            "message": "fake provider failed mid-stream",
            "type": "api_error",
            "code": "upstream_error",
            "param": None,
        }
    }


async def test_anthropic_mid_stream_overload_maps_like_http(
    raw: httpx.AsyncClient, anthropic_upstream: respx.Route
) -> None:
    events = text_only_events("a", "b")[:4]
    events.append(anthropic_error("overloaded_error", "Overloaded"))
    anthropic_upstream.mock(return_value=sse_response(TrackingStream(anthropic_parts(events))))

    response = await raw.post(
        "/v1/chat/completions", json={"model": ant.MODEL, "messages": USER_HI, "stream": True}
    )

    error = json.loads(parse_gateway_sse(response.text)[-1])["error"]
    assert error["code"] == "upstream_overloaded"
    assert error["type"] == "api_error"


async def test_pre_stream_error_is_normal_json(
    raw: httpx.AsyncClient, openai_upstream: respx.Route
) -> None:
    openai_upstream.respond(
        429, json=oai.error_body("Rate limit reached", "requests"), headers={"retry-after": "9"}
    )

    response = await raw.post(
        "/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": USER_HI, "stream": True}
    )

    assert response.status_code == 429
    assert response.headers["content-type"] == "application/json"
    assert response.headers["retry-after"] == "9"
    assert response.json()["error"]["type"] == "rate_limit_error"


# --- client disconnect -------------------------------------------------------------------


def _scope(body: bytes, spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"gw"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("gw", 80),
        "state": {},
    }


@pytest.mark.parametrize("spec_version", ["2.4", "2.0"])
async def test_upstream_closed_when_client_disconnects(
    app: FastAPI, openai_upstream: respx.Route, spec_version: str
) -> None:
    """2.4: the server's send() fails; 2.0: the server reports http.disconnect."""
    tracking = TrackingStream(openai_parts(*[f"w{i} " for i in range(200)]), delay=0.005)
    openai_upstream.mock(return_value=sse_response(tracking))
    body = json.dumps({"model": "gpt-4o-mini", "messages": USER_HI, "stream": True}).encode()

    body_sent = 0
    disconnected = anyio.Event()
    request_read = False

    async def receive() -> dict[str, Any]:
        nonlocal request_read
        if not request_read:
            request_read = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal body_sent
        if message["type"] == "http.response.body" and message.get("body"):
            body_sent += 1
            if body_sent >= 2:
                disconnected.set()
                if spec_version == "2.4":
                    raise OSError("client went away")

    with anyio.fail_after(10), suppress(Exception):
        await app(_scope(body, spec_version), receive, send)

    assert tracking.closed
    assert tracking.yielded < len(tracking.parts)


async def test_provider_stream_closed_when_client_leaves_before_first_byte() -> None:
    closed = False

    async def chunks() -> AsyncIterator[Any]:
        yield  # pragma: no cover

    async def on_close() -> None:
        nonlocal closed
        closed = True

    response = SSEResponse(
        ChunkStream(chunks(), on_close=on_close), include_usage=False, headers={}
    )

    async def failing_send(message: dict[str, Any]) -> None:
        raise OSError("gone before the first byte")

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    with suppress(Exception):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, failing_send)

    assert closed
