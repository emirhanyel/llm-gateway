import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol, runtime_checkable

from gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Usage,
)

logger = logging.getLogger(__name__)


class ProviderError(Exception):
    """An upstream provider failed.

    ``status_code`` is the status the provider returned (or a synthetic one, e.g. 504 for a
    timeout). The API layer maps it to the gateway's response; ``retryable`` tells the
    future router/fallback layer whether trying again (or elsewhere) can help.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        retryable: bool,
        provider: str | None = None,
        code: str | None = None,
        param: str | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.retryable = retryable
        self.provider = provider
        # Upstream's own error code/param, used when the error is passed through to the client.
        self.code = code
        self.param = param
        # Raw Retry-After header value from upstream, forwarded on the gateway's response.
        self.retry_after = retry_after


class UnsupportedFeature(Exception):
    """The request uses a feature the selected provider cannot serve (-> 400).

    Raised instead of silently dropping when ignoring the feature would change what the
    caller gets back (tools, n>1, images, ...); see ADR-004.
    """

    def __init__(self, param: str, message: str) -> None:
        super().__init__(message)
        self.param = param
        self.message = message


class ChunkStream:
    """An opened stream of chunks, returned by ``Provider.open_stream``.

    By the time a provider hands one out, the upstream status and first event have been
    checked (ADR-005). Iterating may still raise ProviderError for mid-stream failures.
    ``aclose()`` must always be called (the API layer does) so the upstream connection is
    released even if the stream was never fully read, or never read at all.
    """

    def __init__(
        self,
        chunks: AsyncIterator[ChatCompletionChunk],
        *,
        on_close: Callable[[], Awaitable[None]] | None = None,
        dropped_params: list[str] | None = None,
        partial_usage: Callable[[], Usage | None] | None = None,
    ) -> None:
        self._chunks = chunks
        self._on_close = on_close
        self._partial_usage = partial_usage
        self._closed = False
        self.dropped_params: list[str] = list(dropped_params or [])

    def partial_usage(self) -> Usage | None:
        """Usage known so far (e.g. prompt tokens sent at stream start), if the provider
        reports any before the final usage chunk."""
        return self._partial_usage() if self._partial_usage is not None else None

    def __aiter__(self) -> "ChunkStream":
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if self._closed:
            raise StopAsyncIteration
        return await self._chunks.__anext__()

    @property
    def closed(self) -> bool:
        return self._closed

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            aclose = getattr(self._chunks, "aclose", None)
            if aclose is not None:
                await aclose()
        finally:
            if self._on_close is not None:
                await self._on_close()


@runtime_checkable
class Provider(Protocol):
    name: str

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse: ...

    async def open_stream(self, req: ChatCompletionRequest) -> ChunkStream:
        """Open a streaming completion.

        Contract: connect, check the upstream status and read the first event *before*
        returning. Any failure up to that point raises ProviderError (or UnsupportedFeature),
        so the gateway can still answer with a normal HTTP error status.
        """
        ...
