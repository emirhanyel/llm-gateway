"""AnthropicProvider in isolation: wire format and error classification (respx-mocked)."""

import json
import logging
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import respx
from pydantic import SecretStr

from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import Provider, ProviderError, UnsupportedFeature
from gateway.providers.openai import REQUEST_TIMEOUT
from gateway.schemas.openai import ChatCompletionRequest
from tests.anthropic_fixtures import API_KEY, BASE_URL, MODEL, error_body, message_body


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def provider(http: httpx.AsyncClient) -> AnthropicProvider:
    return AnthropicProvider(http, SecretStr(API_KEY), BASE_URL + "/", version="2023-06-01")


@pytest.fixture
def upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/messages")


def make_request(**extra: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": MODEL,
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            **extra,
        }
    )


def test_satisfies_provider_protocol(provider: AnthropicProvider) -> None:
    assert isinstance(provider, Provider)


def test_repr_hides_key(provider: AnthropicProvider) -> None:
    assert API_KEY not in repr(provider)


async def test_success(provider: AnthropicProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json=message_body("hello!"))

    resp = await provider.chat(make_request(seed=3))

    assert resp.id == "chatcmpl-msg_01TestMessage"
    assert resp.model == MODEL
    assert resp.choices[0].message.content == "hello!"
    assert resp.usage.total_tokens == 14
    assert resp.dropped_params == ["seed"]
    assert "dropped_params" not in resp.model_dump()


async def test_headers_and_body_sent(provider: AnthropicProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json=message_body())

    await provider.chat(make_request(max_tokens=50, temperature=0.3))

    request = upstream.calls.last.request
    assert str(request.url) == f"{BASE_URL}/messages"
    assert request.headers["x-api-key"] == API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "model": MODEL,
        "system": "sys",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 50,
    }
    assert request.extensions["timeout"] == REQUEST_TIMEOUT.as_dict()


async def test_unsupported_feature_raised_before_any_request(
    provider: AnthropicProvider, upstream: respx.Route
) -> None:
    with pytest.raises(UnsupportedFeature):
        await provider.chat(make_request(n=3))

    assert upstream.call_count == 0


async def test_429_keeps_message_type_and_retry_after(
    provider: AnthropicProvider, upstream: respx.Route
) -> None:
    upstream.respond(
        429,
        json=error_body("rate_limit_error", "Number of requests has exceeded your rate limit"),
        headers={"retry-after": "12"},
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    err = exc_info.value
    assert err.status_code == 429
    assert err.retryable is True
    assert err.retry_after == "12"
    assert err.code == "rate_limit_error"
    assert err.message == "Number of requests has exceeded your rate limit"
    assert upstream.call_count == 1


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (413, False),
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
        (529, True),
    ],
)
async def test_http_error_classification(
    provider: AnthropicProvider, upstream: respx.Route, status: int, retryable: bool
) -> None:
    upstream.respond(status, json=error_body("some_error", "upstream says no"))

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is retryable
    assert exc_info.value.provider == "anthropic"
    assert upstream.call_count == 1  # no retries inside the adapter


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_do_not_echo_upstream_message(
    provider: AnthropicProvider, upstream: respx.Route, status: int
) -> None:
    upstream.respond(
        status, json=error_body("authentication_error", f"invalid x-api-key {API_KEY[:12]}")
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert API_KEY[:12] not in exc_info.value.message
    assert "credentials" in exc_info.value.message


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (httpx.ReadTimeout("read timed out"), 504),
        (httpx.ConnectTimeout("connect timed out"), 504),
        (httpx.PoolTimeout("pool exhausted"), 504),
        (httpx.ConnectError("connection refused"), 502),
    ],
)
async def test_transport_errors(
    provider: AnthropicProvider, upstream: respx.Route, exc: Exception, status: int
) -> None:
    upstream.side_effect = exc

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is True


@pytest.mark.parametrize("body", [{"unexpected": True}, None])
async def test_invalid_success_body(
    provider: AnthropicProvider, upstream: respx.Route, body: object
) -> None:
    if body is None:
        upstream.respond(200, text="not json")
    else:
        upstream.respond(200, json=body)

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is False


async def test_key_and_prompt_never_logged(
    provider: AnthropicProvider, upstream: respx.Route, caplog: pytest.LogCaptureFixture
) -> None:
    upstream.respond(529, json=error_body("overloaded_error", "Overloaded"))
    secret_prompt = "my very private prompt"

    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderError):
        await provider.chat(
            ChatCompletionRequest.model_validate(
                {"model": MODEL, "messages": [{"role": "user", "content": secret_prompt}]}
            )
        )

    assert "529" in caplog.text
    assert API_KEY not in caplog.text
    assert secret_prompt not in caplog.text
