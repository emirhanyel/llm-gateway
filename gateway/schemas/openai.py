"""OpenAI-compatible wire schemas for /v1/chat/completions."""

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

Role = Literal["system", "developer", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]


class ChatMessage(BaseModel):
    # extra="allow" keeps fields like tool_call_id / tool_calls for forwarding.
    model_config = ConfigDict(extra="allow")

    role: Role
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None

    def text(self) -> str:
        """Plain text of the message; text parts of multi-part content are concatenated."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(
            str(part.get("text", "")) for part in self.content if part.get("type") == "text"
        )


class ChatCompletionRequest(BaseModel):
    # Unknown params (seed, response_format, tools, ...) are kept for forwarding upstream.
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    user: str | None = None


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")  # e.g. prompt_tokens_details

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")  # e.g. logprobs

    index: int
    message: ChatMessage
    # Widened to str: upstreams may send values outside FinishReason (e.g. "function_call").
    finish_reason: FinishReason | str | None = "stop"


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


class ChatCompletionResponse(BaseModel):
    # Upstream fields we do not model (system_fingerprint, service_tier, ...) pass through.
    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=_completion_id)
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage

    # Not serialized: request params the provider could not honour and silently dropped.
    # The API layer reports them in the x-gateway-dropped-params header.
    _dropped_params: list[str] = PrivateAttr(default_factory=list)

    @property
    def dropped_params(self) -> list[str]:
        return list(self._dropped_params)

    def with_dropped_params(self, params: list[str]) -> "ChatCompletionResponse":
        self._dropped_params = list(params)
        return self


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None
    param: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
