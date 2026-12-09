"""open_stream() of each provider: the open-before-yield contract, errors, and cleanup."""

import json
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import respx
from pydantic import SecretStr

from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import ChunkStream, ProviderError, UnsupportedFeature
from gateway.providers.fake import FakeProvider, split_words
from gateway.providers.openai import OpenAIProvider
from gateway.schemas.openai import ChatCompletionChunk, ChatCompletionRequest
from tests import anthropic_fixtures as ant
from tests import openai_fixtures as oai
from tests.sse_helpers import (
    TrackingStream,
    anthropic_error,
    anthropic_parts,
    message_start,
    openai_parts,
    sse_response,
    text_only_events,
)


def make_request(model: str, **extra: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hello there"}],
            "stream": True,
            **extra,
        }
    )


async def collect(stream: ChunkStream) -> list[ChatCompletionChunk]:
    try:
        return [chunk async for chunk in stream]
    finally:
        await stream.aclose()


def content(chunks: list[ChatCompletionChunk]) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


# --- Fake --------------------------------------------------------------------------------


async def test_fake_stream_shape() -> None:
    chunks = await collect(await FakeProvider().open_stream(make_request("fake-echo")))

    words = split_words("echo: hello there")
    assert len(chunks) == 1 + len(words) + 2
    assert chunks[0].choices[0].delta.role == "assistant"
    assert [c.choices[0].delta.content for c in chunks[1:-2]] == words
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].is_usage_only
    assert content(chunks) == "echo: hello there"
    assert len({c.id for c in chunks}) == 1


async def test_fake_stream_usage_matches_non_streaming() -> None:
    req = make_request("fake-echo")
    chunks = await collect(await FakeProvider().open_stream(req))

    assert chunks[-1].usage == (await FakeProvider().chat(req)).usage


@pytest.mark.parametrize(("mode", "status"), [("429", 429), ("500", 500), ("timeout", 504)])
async def test_fake_pre_stream_failure_raises_from_open_stream(mode: str, status: int) -> None:
    with pytest.raises(ProviderError) as exc_info:
        await FakeProvider(fail_mode=mode).open_stream(make_request("fake-echo"))  # type: ignore[arg-type]

    assert exc_info.value.status_code == status


async def test_fake_midstream_fails_after_two_content_chunks() -> None:
    stream = await FakeProvider(fail_mode="midstream").open_stream(make_request("fake-echo"))
    received = []

    with pytest.raises(ProviderError):
        async for chunk in stream:
            received.append(chunk)
    await stream.aclose()

    assert received[0].choices[0].delta.role == "assistant"
    assert [c.choices[0].delta.content for c in received[1:]] == ["echo: ", "hello "]


async def test_fake_midstream_does_not_affect_chat() -> None:
    resp = await FakeProvider(fail_mode="midstream").chat(make_request("fake-echo"))

    assert resp.choices[0].message.content == "echo: hello there"


async def test_fake_chunk_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("gateway.providers.fake.asyncio.sleep", fake_sleep)

    await collect(await FakeProvider(chunk_delay_ms=20).open_stream(make_request("fake-echo")))

    assert slept == [0.02] * len(split_words("echo: hello there"))


# --- OpenAI ------------------------------------------------------------------------------


@pytest.fixture
def openai_provider(http: httpx.AsyncClient) -> OpenAIProvider:
    return OpenAIProvider(http, SecretStr(oai.API_KEY), oai.BASE_URL)


@pytest.fixture
def openai_upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=oai.BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/chat/completions")


async def test_openai_stream_success(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    openai_upstream.mock(return_value=sse_response(TrackingStream(openai_parts("Hel", "lo"))))

    chunks = await collect(await openai_provider.open_stream(make_request("gpt-4o-mini", seed=1)))

    assert content(chunks) == "Hello"
    assert chunks[-1].is_usage_only
    assert chunks[-1].model_dump()["system_fingerprint"] == "fp_test"  # extras kept
    sent = json.loads(openai_upstream.calls.last.request.content)
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["seed"] == 1
    assert openai_upstream.calls.last.request.headers["authorization"] == f"Bearer {oai.API_KEY}"


async def test_openai_always_requests_usage_even_if_client_said_no(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    openai_upstream.mock(return_value=sse_response(TrackingStream(openai_parts("x"))))

    await collect(
        await openai_provider.open_stream(
            make_request("gpt-4o-mini", stream_options={"include_usage": False})
        )
    )

    sent = json.loads(openai_upstream.calls.last.request.content)
    assert sent["stream_options"] == {"include_usage": True}


async def test_openai_pre_stream_429_raises_before_any_chunk(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    openai_upstream.respond(
        429, json=oai.error_body("Rate limit reached", "requests"), headers={"retry-after": "5"}
    )

    with pytest.raises(ProviderError) as exc_info:
        await openai_provider.open_stream(make_request("gpt-4o-mini"))

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == "5"
    assert exc_info.value.message == "Rate limit reached"


async def test_openai_error_as_first_event_raises_before_any_chunk(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    body = b'data: {"error": {"message": "server busy", "type": "server_error"}}\n\n'
    tracking = TrackingStream([body])
    openai_upstream.mock(return_value=sse_response(tracking))

    with pytest.raises(ProviderError, match="server busy"):
        await openai_provider.open_stream(make_request("gpt-4o-mini"))

    assert tracking.closed


async def test_openai_connect_error_raises_from_open_stream(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    openai_upstream.side_effect = httpx.ConnectError("refused")

    with pytest.raises(ProviderError) as exc_info:
        await openai_provider.open_stream(make_request("gpt-4o-mini"))

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is True


async def test_openai_non_sse_success_response_is_provider_error(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    openai_upstream.respond(200, json=oai.completion_body())

    with pytest.raises(ProviderError, match="invalid stream"):
        await openai_provider.open_stream(make_request("gpt-4o-mini"))


async def test_openai_mid_stream_error_event(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    parts = openai_parts("a", "b", done=False)[:3]
    parts.append(b'data: {"error": {"message": "stream broke", "type": "server_error"}}\n\n')
    openai_upstream.mock(return_value=sse_response(TrackingStream(parts)))

    stream = await openai_provider.open_stream(make_request("gpt-4o-mini"))
    received = []
    with pytest.raises(ProviderError, match="stream broke"):
        async for chunk in stream:
            received.append(chunk)
    await stream.aclose()

    assert content(received) == "ab"


async def test_openai_mid_stream_read_timeout(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    tracking = TrackingStream(openai_parts("a", "b"), fail_after=2, exc=httpx.ReadTimeout("slow"))
    openai_upstream.mock(return_value=sse_response(tracking))

    stream = await openai_provider.open_stream(make_request("gpt-4o-mini"))
    with pytest.raises(ProviderError) as exc_info:
        await collect(stream)

    assert exc_info.value.status_code == 504
    assert tracking.closed


async def test_openai_upstream_closed_when_consumer_stops_early(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    tracking = TrackingStream(openai_parts(*[f"w{i} " for i in range(50)]))
    openai_upstream.mock(return_value=sse_response(tracking))

    stream = await openai_provider.open_stream(make_request("gpt-4o-mini"))
    await anext(stream)
    await anext(stream)
    assert not tracking.closed

    await stream.aclose()

    assert tracking.closed
    assert tracking.yielded < len(tracking.parts)


async def test_openai_upstream_closed_when_stream_never_read(
    openai_provider: OpenAIProvider, openai_upstream: respx.Route
) -> None:
    tracking = TrackingStream(openai_parts("a"))
    openai_upstream.mock(return_value=sse_response(tracking))

    stream = await openai_provider.open_stream(make_request("gpt-4o-mini"))
    await stream.aclose()

    assert tracking.closed


# --- Anthropic ---------------------------------------------------------------------------


@pytest.fixture
def anthropic_provider(http: httpx.AsyncClient) -> AnthropicProvider:
    return AnthropicProvider(http, SecretStr(ant.API_KEY), ant.BASE_URL)


@pytest.fixture
def anthropic_upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=ant.BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/messages")


async def test_anthropic_stream_success(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    parts = anthropic_parts(text_only_events("Bon", "jour"))
    anthropic_upstream.mock(return_value=sse_response(TrackingStream(parts)))

    stream = await anthropic_provider.open_stream(make_request(ant.MODEL, seed=4))
    chunks = await collect(stream)

    assert content(chunks) == "Bonjour"
    assert chunks[0].id == "chatcmpl-msg_01Stream"
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens == 18
    assert stream.dropped_params == ["seed"]
    request = anthropic_upstream.calls.last.request
    assert json.loads(request.content)["stream"] is True
    assert request.headers["x-api-key"] == ant.API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"


async def test_anthropic_unsupported_feature_before_network(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    with pytest.raises(UnsupportedFeature):
        await anthropic_provider.open_stream(make_request(ant.MODEL, n=2))

    assert anthropic_upstream.call_count == 0


@pytest.mark.parametrize(
    ("status", "error_type"), [(429, "rate_limit_error"), (529, "overloaded_error")]
)
async def test_anthropic_pre_stream_http_error(
    anthropic_provider: AnthropicProvider,
    anthropic_upstream: respx.Route,
    status: int,
    error_type: str,
) -> None:
    anthropic_upstream.respond(status, json=ant.error_body(error_type, "try later"))

    with pytest.raises(ProviderError) as exc_info:
        await anthropic_provider.open_stream(make_request(ant.MODEL))

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is True


async def test_anthropic_error_event_before_first_chunk_raises_from_open_stream(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    tracking = TrackingStream(anthropic_parts([("ping", {}), anthropic_error()]))
    anthropic_upstream.mock(return_value=sse_response(tracking))

    with pytest.raises(ProviderError) as exc_info:
        await anthropic_provider.open_stream(make_request(ant.MODEL))

    assert exc_info.value.status_code == 529
    assert tracking.closed


async def test_anthropic_mid_stream_error_event(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    events = text_only_events("one ", "two")[:5]  # start, ping, block start, 2 deltas
    events.append(anthropic_error("overloaded_error", "Overloaded"))
    anthropic_upstream.mock(return_value=sse_response(TrackingStream(anthropic_parts(events))))

    stream = await anthropic_provider.open_stream(make_request(ant.MODEL))
    received = []
    with pytest.raises(ProviderError) as exc_info:
        async for chunk in stream:
            received.append(chunk)
    await stream.aclose()

    assert content(received) == "one two"
    assert exc_info.value.status_code == 529


async def test_anthropic_empty_stream_is_provider_error(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    anthropic_upstream.mock(return_value=sse_response(TrackingStream([])))

    with pytest.raises(ProviderError, match="without data"):
        await anthropic_provider.open_stream(make_request(ant.MODEL))


async def test_anthropic_upstream_closed_when_consumer_stops_early(
    anthropic_provider: AnthropicProvider, anthropic_upstream: respx.Route
) -> None:
    events = [message_start(), *text_only_events(*[f"w{i} " for i in range(50)])[1:]]
    tracking = TrackingStream(anthropic_parts(events))
    anthropic_upstream.mock(return_value=sse_response(tracking))

    stream = await anthropic_provider.open_stream(make_request(ant.MODEL))
    await anext(stream)
    await anext(stream)
    assert not tracking.closed

    await stream.aclose()

    assert tracking.closed
    assert tracking.yielded < len(tracking.parts)
