"""OpenAI chat completions over plain httpx (no SDK in the request path; see ADR-003)."""

import logging
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from gateway.providers.base import ProviderError
from gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
REQUEST_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)

RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
# Upstream says our credentials are bad: never echo its message (it can contain a key fragment).
_AUTH_STATUSES = frozenset({401, 403})
_MAX_MESSAGE_CHARS = 500


class OpenAIProvider:
    """Forwards OpenAI-format requests as-is. Makes exactly one attempt: no retries here."""

    name = "openai"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"

    def __repr__(self) -> str:  # keep the key out of any repr-based logging
        return f"OpenAIProvider(url={self._url!r})"

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = req.model_dump(exclude_none=True)  # includes extra (unmodelled) params
        headers = {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}

        try:
            response = await self._client.post(
                self._url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT
            )
        except httpx.TimeoutException as exc:  # connect/read/write/pool timeouts
            logger.warning("openai %s for model=%s", type(exc).__name__, req.model)
            raise self._error(504, f"OpenAI request timed out ({type(exc).__name__})") from exc
        except httpx.TransportError as exc:  # ConnectError, ReadError, protocol errors, ...
            logger.warning("openai %s for model=%s", type(exc).__name__, req.model)
            raise self._error(502, f"Could not reach OpenAI ({type(exc).__name__})") from exc

        if response.is_success:
            try:
                return ChatCompletionResponse.model_validate_json(response.content)
            except ValidationError as exc:
                logger.warning("openai returned an unparseable response for model=%s", req.model)
                raise ProviderError(
                    502, "OpenAI returned an invalid response", retryable=False, provider=self.name
                ) from exc

        raise self._http_error(response, req.model)

    def _error(self, status: int, message: str) -> ProviderError:
        return ProviderError(status, message, retryable=True, provider=self.name)

    def _http_error(self, response: httpx.Response, model: str) -> ProviderError:
        status = response.status_code
        logger.warning("openai returned HTTP %s for model=%s", status, model)
        error = _upstream_error(response)

        if status in _AUTH_STATUSES:
            message = f"OpenAI rejected the gateway's credentials (HTTP {status})"
        else:
            message = str(error.get("message") or response.reason_phrase or f"HTTP {status}")
            message = message[:_MAX_MESSAGE_CHARS]

        return ProviderError(
            status,
            message,
            retryable=status in RETRYABLE_STATUSES,
            provider=self.name,
            code=_str_or_none(error.get("code")),
            param=_str_or_none(error.get("param")),
            retry_after=response.headers.get("retry-after"),
        )


def _upstream_error(response: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of an OpenAI error body, or {} if the body is not one."""
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def _str_or_none(value: object) -> str | None:
    return None if value is None else str(value)
