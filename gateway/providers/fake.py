import asyncio
import re
import time
from collections.abc import AsyncIterator
from typing import Literal

from gateway.providers.base import ChunkStream, ProviderError
from gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    Usage,
    completion_id,
)

# "midstream" only affects streaming: the stream fails after two content chunks.
FailMode = Literal["timeout", "500", "429", "midstream"]
MIDSTREAM_FAIL_AFTER = 2


def count_tokens(text: str) -> int:
    """Deterministic stand-in for a tokenizer: ~4 characters per token, at least 1."""
    return max(1, len(text) // 4)


def split_words(text: str) -> list[str]:
    """Words with their trailing whitespace, so that "".join(...) == text."""
    return re.findall(r"\S+\s*|\s+", text)


class FakeProvider:
    """Deterministic provider for tests and local development.

    Replies "echo: <last user message>". ``fail_mode`` makes every call fail the same way,
    without sleeping, so failure paths are fast and reproducible.
    """

    name = "fake"

    def __init__(
        self,
        latency_ms: int = 0,
        fail_mode: FailMode | None = None,
        chunk_delay_ms: int = 0,
    ) -> None:
        if latency_ms < 0 or chunk_delay_ms < 0:
            raise ValueError("latency_ms and chunk_delay_ms must be >= 0")
        self.latency_ms = latency_ms
        self.fail_mode = fail_mode
        self.chunk_delay_ms = chunk_delay_ms

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        await self._start()
        reply, usage = self._reply(req)
        return ChatCompletionResponse(
            model=req.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

    async def open_stream(self, req: ChatCompletionRequest) -> ChunkStream:
        await self._start()  # pre-stream failures raise here, before any chunk
        reply, usage = self._reply(req)
        cid, created = completion_id(), int(time.time())

        def chunk(**fields: object) -> ChatCompletionChunk:
            return ChatCompletionChunk(id=cid, created=created, model=req.model, **fields)  # type: ignore[arg-type]

        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            yield chunk(choices=[ChunkChoice(delta=ChoiceDelta(role="assistant", content=""))])
            for sent, word in enumerate(split_words(reply), start=1):
                if self.chunk_delay_ms:
                    await asyncio.sleep(self.chunk_delay_ms / 1000)
                yield chunk(choices=[ChunkChoice(delta=ChoiceDelta(content=word))])
                if self.fail_mode == "midstream" and sent == MIDSTREAM_FAIL_AFTER:
                    break
            if self.fail_mode == "midstream":
                raise ProviderError(
                    500, "fake provider failed mid-stream", retryable=True, provider=self.name
                )
            yield chunk(choices=[ChunkChoice(finish_reason="stop")])
            yield chunk(usage=usage)

        return ChunkStream(chunks())

    async def _start(self) -> None:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        self._maybe_fail()

    def _reply(self, req: ChatCompletionRequest) -> tuple[str, Usage]:
        last_user = next((m for m in reversed(req.messages) if m.role == "user"), None)
        reply = f"echo: {last_user.text() if last_user else ''}"
        prompt_tokens = count_tokens("".join(m.text() for m in req.messages))
        completion_tokens = count_tokens(reply)
        return reply, Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    def _maybe_fail(self) -> None:
        match self.fail_mode:
            case None | "midstream":
                return
            case "timeout":
                raise ProviderError(
                    504, "fake provider timed out", retryable=True, provider=self.name
                )
            case "500":
                raise ProviderError(
                    500, "fake provider internal error", retryable=True, provider=self.name
                )
            case "429":
                raise ProviderError(
                    429, "fake provider rate limit exceeded", retryable=True, provider=self.name
                )
