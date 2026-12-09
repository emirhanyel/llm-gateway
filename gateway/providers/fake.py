import asyncio
from typing import Literal

from gateway.providers.base import ProviderError
from gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)

FailMode = Literal["timeout", "500", "429"]


def count_tokens(text: str) -> int:
    """Deterministic stand-in for a tokenizer: ~4 characters per token, at least 1."""
    return max(1, len(text) // 4)


class FakeProvider:
    """Deterministic provider for tests and local development.

    Replies "echo: <last user message>". ``fail_mode`` makes every call fail the same way,
    without sleeping, so failure paths are fast and reproducible.
    """

    name = "fake"

    def __init__(self, latency_ms: int = 0, fail_mode: FailMode | None = None) -> None:
        if latency_ms < 0:
            raise ValueError("latency_ms must be >= 0")
        self.latency_ms = latency_ms
        self.fail_mode = fail_mode

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        self._maybe_fail()

        last_user = next((m for m in reversed(req.messages) if m.role == "user"), None)
        reply = f"echo: {last_user.text() if last_user else ''}"
        prompt_tokens = count_tokens("".join(m.text() for m in req.messages))
        completion_tokens = count_tokens(reply)

        return ChatCompletionResponse(
            model=req.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    def _maybe_fail(self) -> None:
        match self.fail_mode:
            case None:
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
