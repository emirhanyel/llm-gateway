"""OpenAIProvider in isolation: wire format and error classification (respx-mocked)."""

import json
import logging
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import respx
from pydantic import SecretStr

from gateway.providers.base import Provider, ProviderError
from gateway.providers.openai import REQUEST_TIMEOUT, OpenAIProvider
from gateway.schemas.openai import ChatCompletionRequest
from tests.openai_fixtures import API_KEY, BASE_URL, completion_body, error_body


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def provider(http: httpx.AsyncClient) -> OpenAIProvider:
    return OpenAIProvider(http, SecretStr(API_KEY), BASE_URL + "/")  # trailing slash tolerated


@pytest.fixture
def upstream() -> Iterator[respx.Route]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as mock:
        yield mock.post("/chat/completions")


def make_request(**extra: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], **extra}
    )


def test_satisfies_provider_protocol(provider: OpenAIProvider) -> None:
    assert isinstance(provider, Provider)


def test_repr_hides_key(provider: OpenAIProvider) -> None:
    assert API_KEY not in repr(provider)


async def test_success_parses_response(provider: OpenAIProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json=completion_body("hello!"))

    resp = await provider.chat(make_request())

    assert resp.id == "chatcmpl-upstream123"
    assert resp.choices[0].message.content == "hello!"
    assert resp.usage.total_tokens == 12
    # Unknown upstream fields are kept rather than rejected or dropped.
    dumped = resp.model_dump()
    assert dumped["system_fingerprint"] == "fp_test"
    assert dumped["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}


async def test_request_wire_format(provider: OpenAIProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json=completion_body())

    await provider.chat(
        make_request(temperature=0.5, seed=42, response_format={"type": "json_object"})
    )

    request = upstream.calls.last.request
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    body = json.loads(request.content)
    assert body == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.5,
        "stream": False,
        "seed": 42,
        "response_format": {"type": "json_object"},
    }


async def test_per_request_timeout(provider: OpenAIProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json=completion_body())

    await provider.chat(make_request())

    assert upstream.calls.last.request.extensions["timeout"] == REQUEST_TIMEOUT.as_dict()
    assert REQUEST_TIMEOUT.as_dict() == {"connect": 5.0, "read": 120.0, "write": 10.0, "pool": 5.0}


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (422, False),
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
    ],
)
async def test_http_error_classification(
    provider: OpenAIProvider, upstream: respx.Route, status: int, retryable: bool
) -> None:
    upstream.respond(status, json=error_body("upstream says no", code="some_code"))

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    err = exc_info.value
    assert err.status_code == status
    assert err.retryable is retryable
    assert err.provider == "openai"
    assert upstream.call_count == 1  # no retries inside the adapter


async def test_upstream_message_code_and_retry_after_preserved(
    provider: OpenAIProvider, upstream: respx.Route
) -> None:
    upstream.respond(
        429,
        json=error_body("Rate limit reached for gpt-4o-mini", "requests", "rate_limit_exceeded"),
        headers={"Retry-After": "7"},
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    err = exc_info.value
    assert err.message == "Rate limit reached for gpt-4o-mini"
    assert err.code == "rate_limit_exceeded"
    assert err.retry_after == "7"


async def test_non_json_error_body(provider: OpenAIProvider, upstream: respx.Route) -> None:
    upstream.respond(502, text="<html>Bad Gateway</html>")

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "Bad Gateway"


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_do_not_echo_upstream_message(
    provider: OpenAIProvider, upstream: respx.Route, status: int
) -> None:
    upstream.respond(status, json=error_body(f"Incorrect API key provided: {API_KEY[:8]}***"))

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert API_KEY[:8] not in exc_info.value.message
    assert "credentials" in exc_info.value.message


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (httpx.ReadTimeout("read timed out"), 504),
        (httpx.PoolTimeout("pool exhausted"), 504),
        (httpx.ConnectTimeout("connect timed out"), 504),
        (httpx.ConnectError("connection refused"), 502),
        (httpx.RemoteProtocolError("peer closed"), 502),
    ],
)
async def test_transport_errors_are_retryable(
    provider: OpenAIProvider, upstream: respx.Route, exc: Exception, status: int
) -> None:
    upstream.side_effect = exc

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is True
    assert upstream.call_count == 1


async def test_invalid_success_body(provider: OpenAIProvider, upstream: respx.Route) -> None:
    upstream.respond(200, json={"unexpected": True})

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.status_code == 502


async def test_key_and_body_never_logged(
    provider: OpenAIProvider, upstream: respx.Route, caplog: pytest.LogCaptureFixture
) -> None:
    upstream.respond(500, json=error_body("boom"))
    secret_prompt = "my very private prompt"

    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderError):
        await provider.chat(
            ChatCompletionRequest.model_validate(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": secret_prompt}]}
            )
        )

    assert "500" in caplog.text
    assert API_KEY not in caplog.text
    assert secret_prompt not in caplog.text
