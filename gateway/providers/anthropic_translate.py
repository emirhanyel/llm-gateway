"""OpenAI chat completions <-> Anthropic Messages translation.

Pure code only: no I/O, no settings lookups, no clock reads apart from the response models'
own ``created`` defaults. The policy for each request parameter (translate, drop and report,
or reject) is recorded in ADR-004; streaming translation in ADR-005.
"""

from typing import Any

from gateway.providers.base import ProviderError, UnsupportedFeature
from gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    FinishReason,
    Usage,
)

DEFAULT_MAX_TOKENS = 1024

# Ignoring these would silently change what the caller gets back, so they are rejected.
REJECTED_PARAMS = ("tools", "tool_choice", "functions", "function_call")
# Extras that are translated (or are a no-op at their default), so never reported as dropped.
_CONSUMED_EXTRAS = frozenset({"max_completion_tokens", "n"})
# Message fields that mean tool calling, which v1 does not translate.
_REJECTED_MESSAGE_FIELDS = ("tool_calls", "function_call")
# Drop-and-report params named in ADR-004. Any other unknown extra is dropped the same way;
# this list only documents the ones we expect to see.
KNOWN_DROPPED_PARAMS = (
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "top_logprobs",
    "response_format",
    "logit_bias",
    "parallel_tool_calls",
)
# Current Claude models reject non-default sampling params with a 400 (and API version
# 2026-10-21 rejects them on every model), so they are dropped rather than forwarded.
DROPPED_SAMPLING_PARAMS = ("temperature", "top_p")

_STOP_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
}

TextBlock = dict[str, str]


def to_anthropic(
    req: ChatCompletionRequest, *, default_max_tokens: int = DEFAULT_MAX_TOKENS
) -> tuple[dict[str, Any], list[str]]:
    """Build an Anthropic Messages request body.

    Returns ``(body, dropped)``: ``dropped`` names every parameter that was not forwarded
    in request order.
    Raises UnsupportedFeature for anything that cannot be served faithfully.
    """
    extras: dict[str, Any] = dict(req.model_extra or {})
    _reject_unsupported_params(extras)

    dropped: list[str] = []
    system, messages = _translate_messages(req.messages, dropped)

    body: dict[str, Any] = {"model": req.model, "messages": messages}
    if system:
        body["system"] = system
    body["max_tokens"] = req.max_tokens or extras.get("max_completion_tokens") or default_max_tokens

    for param in DROPPED_SAMPLING_PARAMS:
        if getattr(req, param) is not None:
            dropped.append(param)
    if req.stop:
        body["stop_sequences"] = [req.stop] if isinstance(req.stop, str) else list(req.stop)
    if req.user is not None:
        body["metadata"] = {"user_id": req.user}

    for key, value in extras.items():
        if value is not None and key not in _CONSUMED_EXTRAS:
            dropped.append(key)
    return body, _dedupe(dropped)


def from_anthropic(resp: dict[str, Any], model: str) -> ChatCompletionResponse:
    """Convert an Anthropic Messages response into an OpenAI chat completion.

    Raises ValueError if ``resp`` does not have the shape of a Messages response.
    """
    try:
        message_id = str(resp["id"])
        blocks = resp["content"]
        text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        usage = resp["usage"]
        if "input_tokens" not in usage or "output_tokens" not in usage:
            raise KeyError("usage")
        openai_usage = usage_from_anthropic(usage)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("malformed Anthropic Messages response") from exc

    return ChatCompletionResponse(
        id=f"chatcmpl-{message_id}",
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=text),
                finish_reason=finish_reason(resp.get("stop_reason")),
            )
        ],
        usage=openai_usage,
    )


def finish_reason(stop_reason: object) -> FinishReason:
    return _STOP_REASONS.get(str(stop_reason), "stop")


def usage_from_anthropic(usage: dict[str, Any]) -> Usage:
    """OpenAI usage from Anthropic usage; cache tokens count as prompt tokens.

    Raw Anthropic fields ride along as extras (input_tokens, cache_*, service_tier, ...).
    """
    output_tokens = int(usage.get("output_tokens") or 0)
    prompt_tokens = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=output_tokens,
        total_tokens=prompt_tokens + output_tokens,
        **{k: v for k, v in usage.items() if v is not None},
    )


# Anthropic error types (in error bodies and stream "error" events) -> HTTP status.
_ERROR_TYPE_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}
_RETRYABLE_ERROR_STATUSES = frozenset({429, 500, 529})


def stream_error(data: dict[str, Any]) -> ProviderError:
    """ProviderError for an Anthropic stream ``error`` event."""
    error = data.get("error") if isinstance(data.get("error"), dict) else {}
    error_type = str(error.get("type") or "api_error")
    status = _ERROR_TYPE_STATUS.get(error_type, 500)
    return ProviderError(
        status,
        str(error.get("message") or "Anthropic stream error")[:500],
        retryable=status in _RETRYABLE_ERROR_STATUSES,
        provider="anthropic",
        code=error_type,
    )


class StreamTranslator:
    """Turns Anthropic Messages stream events into OpenAI chat completion chunks.

    Stateful but pure: ``feed(event, data)`` returns the chunks for one event. Thinking,
    signature and tool-input deltas are ignored; an ``error`` event raises ProviderError.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self._id = "chatcmpl-anthropic"
        self._created: int | None = None
        self._usage: dict[str, Any] = {}

    def feed(self, event: str, data: dict[str, Any]) -> list[ChatCompletionChunk]:
        try:
            return self._feed(event, data)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed Anthropic stream event {event!r}") from exc

    def _feed(self, event: str, data: dict[str, Any]) -> list[ChatCompletionChunk]:
        match event:
            case "message_start":
                message = data["message"]
                self._id = f"chatcmpl-{message['id']}"
                self._merge_usage(message.get("usage"))
                return [self._chunk(delta=ChoiceDelta(role="assistant", content=""))]
            case "content_block_delta":
                delta = data["delta"]
                if delta["type"] == "text_delta":
                    return [self._chunk(delta=ChoiceDelta(content=delta["text"]))]
                return []  # thinking_delta, signature_delta, input_json_delta, ...
            case "message_delta":
                self._merge_usage(data.get("usage"))
                reason = finish_reason(data["delta"].get("stop_reason"))
                return [self._chunk(finish_reason=reason)]
            case "message_stop":
                return [self._usage_chunk()]
            case "error":
                raise stream_error(data)
            case _:  # ping, content_block_start/stop, future event types
                return []

    def partial_usage(self) -> Usage | None:
        """Usage so far: exact prompt/cache tokens once message_start has been seen."""
        if "input_tokens" not in self._usage:
            return None
        return usage_from_anthropic(self._usage)

    def _merge_usage(self, usage: dict[str, Any] | None) -> None:
        if usage:
            self._usage.update({k: v for k, v in usage.items() if v is not None})

    def _base(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"id": self._id, "model": self.model}
        if self._created is not None:
            fields["created"] = self._created
        return fields

    def _chunk(
        self, *, delta: ChoiceDelta | None = None, finish_reason: str | None = None
    ) -> ChatCompletionChunk:
        chunk = ChatCompletionChunk(
            **self._base(),
            choices=[ChunkChoice(delta=delta or ChoiceDelta(), finish_reason=finish_reason)],
        )
        self._created = chunk.created  # every chunk of one stream shares `created`
        return chunk

    def _usage_chunk(self) -> ChatCompletionChunk:
        chunk = ChatCompletionChunk(**self._base(), usage=usage_from_anthropic(self._usage))
        self._created = chunk.created
        return chunk


def _reject_unsupported_params(extras: dict[str, Any]) -> None:
    n = extras.get("n")
    if n is not None and n != 1:
        raise UnsupportedFeature("n", "n > 1 is not supported for Anthropic models")
    for key in REJECTED_PARAMS:
        if extras.get(key) is not None:
            raise UnsupportedFeature(
                key, f"'{key}' is not supported for Anthropic models (tool calling is not in v1)"
            )


def _translate_messages(
    messages: list[ChatMessage], dropped: list[str]
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    turns: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        if msg.role == "tool":
            raise UnsupportedFeature(
                f"messages[{i}].role",
                "role 'tool' is not supported for Anthropic models (tool calling is not in v1)",
            )
        for field in _REJECTED_MESSAGE_FIELDS:
            if (msg.model_extra or {}).get(field) is not None:
                raise UnsupportedFeature(
                    f"messages[{i}].{field}",
                    f"'{field}' is not supported for Anthropic models (tool calling is not in v1)",
                )
        if msg.name is not None:
            dropped.append("messages[].name")
        for key, value in (msg.model_extra or {}).items():
            if value is not None:
                dropped.append(f"messages[].{key}")

        content = _translate_content(msg, i)
        if msg.role in ("system", "developer"):
            system_parts.append(_blocks_text(content))
            continue
        if content is None:
            continue
        if turns and turns[-1]["role"] == msg.role:
            turns[-1]["content"] = _as_blocks(turns[-1]["content"]) + _as_blocks(content)
        else:
            turns.append({"role": msg.role, "content": content})

    return "\n\n".join(part for part in system_parts if part), turns


def _translate_content(msg: ChatMessage, index: int) -> str | list[TextBlock] | None:
    if msg.content is None or isinstance(msg.content, str):
        return msg.content
    blocks: list[TextBlock] = []
    for part in msg.content:
        part_type = part.get("type")
        if part_type != "text":
            raise UnsupportedFeature(
                f"messages[{index}].content",
                f"content part type '{part_type}' is not supported for Anthropic models yet",
            )
        blocks.append({"type": "text", "text": str(part.get("text", ""))})
    return blocks


def _as_blocks(content: str | list[TextBlock]) -> list[TextBlock]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _blocks_text(content: str | list[TextBlock] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(block["text"] for block in content)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
