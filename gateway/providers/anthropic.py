"""Anthropic Messages API over plain httpx (no SDK in the request path; see ADR-003/004)."""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from httpx_sse import ServerSentEvent
from pydantic import SecretStr

from gateway.providers.anthropic_translate import (
    DEFAULT_MAX_TOKENS,
    StreamTranslator,
    from_anthropic,
    to_anthropic,
)
from gateway.providers.base import ChunkStream, ProviderError
from gateway.providers.http_common import REQUEST_TIMEOUT, open_sse
from gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_VERSION = "2023-06-01"

# 529 is Anthropic's "overloaded_error".
RETRYABLE_STATUSES = frozenset({429, 529})
_AUTH_STATUSES = frozenset({401, 403})
_MAX_MESSAGE_CHARS = 500


class AnthropicProvider:
    """Translates OpenAI-format requests to the Messages API. One attempt, no retries."""

    name = "anthropic"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        base_url: str = DEFAULT_BASE_URL,
        *,
        version: str = DEFAULT_VERSION,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/messages"
        self._version = version
        self._default_max_tokens = default_max_tokens

    def __repr__(self) -> str:  # keep the key out of any repr-based logging
        return f"AnthropicProvider(url={self._url!r}, version={self._version!r})"

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        # UnsupportedFeature propagates before any network call.
        payload, dropped = to_anthropic(req, default_max_tokens=self._default_max_tokens)
        headers = self._headers()

        try:
            response = await self._client.post(
                self._url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT
            )
        except httpx.TimeoutException as exc:
            logger.warning("anthropic %s for model=%s", type(exc).__name__, req.model)
            raise self._error(504, f"Anthropic request timed out ({type(exc).__name__})") from exc
        except httpx.TransportError as exc:
            logger.warning("anthropic %s for model=%s", type(exc).__name__, req.model)
            raise self._error(502, f"Could not reach Anthropic ({type(exc).__name__})") from exc

        if not response.is_success:
            raise self._http_error(response, req.model)

        try:
            completion = from_anthropic(response.json(), req.model)
        except ValueError as exc:  # includes JSON decode errors
            logger.warning("anthropic returned an unparseable response for model=%s", req.model)
            raise ProviderError(
                502, "Anthropic returned an invalid response", retryable=False, provider=self.name
            ) from exc
        if dropped:
            logger.debug("anthropic dropped params for model=%s: %s", req.model, dropped)
        return completion.with_dropped_params(dropped)

    async def open_stream(self, req: ChatCompletionRequest) -> ChunkStream:
        # UnsupportedFeature propagates before any network call.
        payload, dropped = to_anthropic(req, default_max_tokens=self._default_max_tokens)
        payload["stream"] = True
        translator = StreamTranslator(req.model)

        events, stack = await open_sse(
            self._client,
            self._url,
            payload=payload,
            headers=self._headers(),
            provider=self.name,
            label="Anthropic",
            model=req.model,
            http_error=lambda response: self._http_error(response, req.model),
        )
        try:
            # Validate before handing the stream out: read until the first chunk exists
            # (normally message_start), so an early error event is still a normal HTTP error.
            first: list[ChatCompletionChunk] = []
            while not first:
                event = await anext(events, None)
                if event is None:
                    raise ProviderError(
                        502,
                        "Anthropic ended the stream without data",
                        retryable=True,
                        provider=self.name,
                    )
                first = self._translate(translator, event)
        except BaseException:
            await stack.aclose()
            raise

        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in first:
                yield chunk
            async for event in events:
                for chunk in self._translate(translator, event):
                    yield chunk

        return ChunkStream(
            chunks(),
            on_close=stack.aclose,
            dropped_params=dropped,
            partial_usage=translator.partial_usage,
        )

    def _translate(
        self, translator: StreamTranslator, event: ServerSentEvent
    ) -> list[ChatCompletionChunk]:
        if not event.data:
            return []
        try:
            return translator.feed(event.event, json.loads(event.data))
        except ValueError as exc:  # bad JSON or malformed event
            logger.warning("anthropic sent an unparseable %r stream event", event.event)
            raise ProviderError(
                502,
                "Anthropic returned an invalid stream event",
                retryable=False,
                provider=self.name,
            ) from exc

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key.get_secret_value(),
            "anthropic-version": self._version,
            "content-type": "application/json",
        }

    def _error(self, status: int, message: str) -> ProviderError:
        return ProviderError(status, message, retryable=True, provider=self.name)

    def _http_error(self, response: httpx.Response, model: str) -> ProviderError:
        status = response.status_code
        logger.warning(
            "anthropic returned HTTP %s for model=%s (request-id=%s)",
            status,
            model,
            response.headers.get("request-id"),
        )
        error = _upstream_error(response)

        if status in _AUTH_STATUSES:
            message = f"Anthropic rejected the gateway's credentials (HTTP {status})"
        else:
            message = str(error.get("message") or response.reason_phrase or f"HTTP {status}")
            message = message[:_MAX_MESSAGE_CHARS]

        error_type = error.get("type")
        return ProviderError(
            status,
            message,
            retryable=status in RETRYABLE_STATUSES or status >= 500,
            provider=self.name,
            code=str(error_type) if error_type else None,
            retry_after=response.headers.get("retry-after"),
        )


def _upstream_error(response: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of ``{"type": "error", "error": {...}}``, or {}."""
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}
