"""Server-sent events framing for streamed chat completions (see ADR-005)."""

import logging
from collections.abc import AsyncGenerator

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from gateway.api.errors import provider_error_response
from gateway.observability.metrics import RequestMetrics
from gateway.observability.usage import Status
from gateway.providers.base import ChunkStream, ProviderError
from gateway.schemas.openai import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)

DONE = "data: [DONE]\n\n"
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def sse_data(payload: str) -> str:
    return f"data: {payload}\n\n"


async def sse_events(
    stream: ChunkStream, *, include_usage: bool, metrics: RequestMetrics | None = None
) -> AsyncGenerator[str, None]:
    """Frame chunks as SSE; ``[DONE]`` only after a clean finish.

    A mid-stream failure becomes one ``data: {"error": ...}`` event and the stream ends
    without ``[DONE]``. The provider stream is always closed, which releases the upstream
    connection (also when the client disconnects and this generator is closed early).
    If the generator is closed before it finishes, the request is recorded as
    ``client_cancelled``.
    """
    outcome: Status | None = None
    try:
        async for chunk in stream:
            if metrics is not None:
                metrics.observe_chunk(chunk)
            if chunk.is_usage_only and not include_usage:
                continue  # usage is always requested upstream, forwarded only on request
            yield sse_data(chunk.model_dump_json(exclude_none=True))
        outcome = "success"
        yield DONE
    except ProviderError as exc:
        logger.warning("stream failed mid-way (%s): %s", exc.provider, exc.message)
        status, body = provider_error_response(exc)
        outcome = "error"
        if metrics is not None:
            metrics.error(status, body.error.code)
        yield sse_data(body.model_dump_json())
    except Exception:
        logger.exception("unexpected error while streaming")
        outcome = "error"
        if metrics is not None:
            metrics.error(500, "internal_error")
        body = ErrorResponse(
            error=ErrorDetail(message="internal error while streaming", type="api_error")
        )
        yield sse_data(body.model_dump_json())
    finally:
        with anyio.CancelScope(shield=True):
            await stream.aclose()
        if metrics is not None:
            _finish(metrics, stream, outcome or "client_cancelled")


def _finish(metrics: RequestMetrics, stream: ChunkStream, status: Status) -> None:
    try:
        metrics.partial_usage = stream.partial_usage()
    except Exception:
        logger.exception("failed to read partial usage")
    metrics.finish(status)


class SSEResponse(StreamingResponse):
    """Streams a ChunkStream as SSE and always releases it when the response ends.

    Starlette leaves the body iterator suspended when the client disconnects (the send
    fails), and never starts it at all if the disconnect comes before the first byte, so
    cleanup would otherwise wait for garbage collection. Closing the generator *and* the
    provider stream here releases the upstream connection immediately in every case.
    """

    def __init__(
        self,
        stream: ChunkStream,
        *,
        include_usage: bool,
        headers: dict[str, str],
        metrics: RequestMetrics | None = None,
    ) -> None:
        events = sse_events(stream, include_usage=include_usage, metrics=metrics)
        super().__init__(events, media_type="text/event-stream", headers=headers)
        self._events = events
        self._stream = stream
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._events.aclose()
                finally:
                    await self._stream.aclose()  # idempotent
                    if self._metrics is not None:  # no-op if the generator recorded it
                        _finish(self._metrics, self._stream, "client_cancelled")
