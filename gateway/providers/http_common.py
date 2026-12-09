"""HTTP plumbing shared by the httpx-based adapters: timeouts, transport errors, SSE."""

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AsyncExitStack
from typing import Any

import httpx
from httpx_sse import EventSource, ServerSentEvent, SSEError

from gateway.providers.base import ProviderError

logger = logging.getLogger(__name__)

# connect/pool short so a dead upstream or exhausted pool fails fast; read long because a
# completion (or the gap between stream events) can take a while. See ADR-003.
REQUEST_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)


def transport_error(exc: Exception, *, provider: str, label: str, model: str) -> ProviderError:
    """Map an httpx transport failure to a retryable ProviderError (timeouts -> 504)."""
    logger.warning("%s %s for model=%s", provider, type(exc).__name__, model)
    if isinstance(exc, httpx.TimeoutException):
        status, message = 504, f"{label} request timed out ({type(exc).__name__})"
    else:
        status, message = 502, f"Could not reach {label} ({type(exc).__name__})"
    return ProviderError(status, message, retryable=True, provider=provider)


async def open_sse(
    client: httpx.AsyncClient,
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    provider: str,
    label: str,
    model: str,
    http_error: Callable[[httpx.Response], ProviderError],
) -> tuple[AsyncIterator[ServerSentEvent], AsyncExitStack]:
    """POST and open an SSE response, failing with ProviderError on a bad status.

    Returns ``(events, stack)``. ``events`` maps transport/SSE failures to ProviderError while
    iterating; ``stack.aclose()`` releases the upstream response and must always be called.
    The request is made with ``client.stream(...)`` so closing the stack closes the response.
    """
    stack = AsyncExitStack()
    try:
        try:
            response = await stack.enter_async_context(
                client.stream("POST", url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT)
            )
            if not response.is_success:
                await response.aread()  # small error body; needed to parse the message
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise transport_error(exc, provider=provider, label=label, model=model) from exc
        if not response.is_success:
            raise http_error(response)

        raw_events = EventSource(response).aiter_sse()
        stack.push_async_callback(raw_events.aclose)
        events = _guarded(raw_events, provider=provider, label=label, model=model)
        stack.push_async_callback(events.aclose)
        return events, stack
    except BaseException:
        await stack.aclose()
        raise


async def _guarded(
    events: AsyncIterator[ServerSentEvent], *, provider: str, label: str, model: str
) -> AsyncGenerator[ServerSentEvent, None]:
    while True:
        try:
            event = await anext(events)
        except StopAsyncIteration:
            return
        except SSEError as exc:  # subclass of httpx.TransportError, so it must come first
            logger.warning("%s returned a non-SSE response for model=%s", provider, model)
            raise ProviderError(
                502, f"{label} returned an invalid stream", retryable=False, provider=provider
            ) from exc
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise transport_error(exc, provider=provider, label=label, model=model) from exc
        yield event
