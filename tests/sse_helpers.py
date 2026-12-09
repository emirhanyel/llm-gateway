"""Builders for upstream SSE bodies and a byte stream that records being closed."""

import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx

SSE_HEADERS = {"content-type": "text/event-stream"}


class TrackingStream(httpx.AsyncByteStream):
    """Upstream response body that records how much was read and whether it was closed."""

    def __init__(
        self,
        parts: list[bytes],
        *,
        delay: float = 0.0,
        fail_after: int | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.parts = parts
        self.delay = delay
        self.fail_after = fail_after
        self.exc = exc or httpx.ReadError("connection reset")
        self.yielded = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            if self.fail_after is not None and self.yielded >= self.fail_after:
                raise self.exc
            if self.delay:
                await anyio.sleep(self.delay)
            self.yielded += 1
            yield part

    async def aclose(self) -> None:
        self.closed = True


def sse_response(stream: TrackingStream, status: int = 200) -> httpx.Response:
    return httpx.Response(status, headers=SSE_HEADERS, stream=stream)


# --- OpenAI ------------------------------------------------------------------------------


def openai_chunk(
    content: str | None = None,
    *,
    role: str | None = None,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    choices = (
        []
        if usage is not None
        else [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}]
    )
    return {
        "id": "chatcmpl-upstreamstream",
        "object": "chat.completion.chunk",
        "created": 1_765_000_000,
        "model": model,
        "system_fingerprint": "fp_test",
        "choices": choices,
        "usage": usage,
    }


def openai_parts(*words: str, done: bool = True) -> list[bytes]:
    """A complete OpenAI stream, one SSE event per part: role, words, finish, usage, [DONE]."""
    events = [openai_chunk("", role="assistant")]
    events += [openai_chunk(word) for word in words]
    events.append(openai_chunk(finish_reason="stop"))
    events.append(
        openai_chunk(usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12})
    )
    parts = [f"data: {json.dumps(e)}\n\n".encode() for e in events]
    if done:
        parts.append(b"data: [DONE]\n\n")
    return parts


# --- Anthropic ---------------------------------------------------------------------------


def anthropic_event(name: str, data: dict[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()


def message_start(
    input_tokens: int = 12, cache_creation: int = 0, cache_read: int = 0
) -> tuple[str, dict[str, Any]]:
    return (
        "message_start",
        {
            "message": {
                "id": "msg_01Stream",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "cache_creation_input_tokens": cache_creation,
                    "cache_read_input_tokens": cache_read,
                    "output_tokens": 1,
                },
            }
        },
    )


def text_block(index: int, *texts: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = [
        ("content_block_start", {"index": index, "content_block": {"type": "text", "text": ""}})
    ]
    events += [
        ("content_block_delta", {"index": index, "delta": {"type": "text_delta", "text": t}})
        for t in texts
    ]
    events.append(("content_block_stop", {"index": index}))
    return events


def thinking_block(index: int) -> list[tuple[str, dict[str, Any]]]:
    return [
        (
            "content_block_start",
            {"index": index, "content_block": {"type": "thinking", "thinking": ""}},
        ),
        (
            "content_block_delta",
            {"index": index, "delta": {"type": "thinking_delta", "thinking": "Let me think"}},
        ),
        (
            "content_block_delta",
            {"index": index, "delta": {"type": "signature_delta", "signature": "c2lnbmF0dXJl"}},
        ),
        ("content_block_stop", {"index": index}),
    ]


def message_end(
    stop_reason: str = "end_turn", output_tokens: int = 6
) -> list[tuple[str, dict[str, Any]]]:
    return [
        (
            "message_delta",
            {
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        ),
        ("message_stop", {}),
    ]


def anthropic_error(
    type_: str = "overloaded_error", message: str = "Overloaded"
) -> tuple[str, dict[str, Any]]:
    return ("error", {"error": {"type": type_, "message": message}})


def text_only_events(*texts: str) -> list[tuple[str, dict[str, Any]]]:
    return [message_start(), ("ping", {}), *text_block(0, *texts), *message_end()]


def anthropic_parts(events: list[tuple[str, dict[str, Any]]]) -> list[bytes]:
    return [anthropic_event(name, data) for name, data in events]


# --- gateway output ----------------------------------------------------------------------


def parse_gateway_sse(text: str) -> list[str]:
    """Data payloads of the gateway's SSE body, in order (``[DONE]`` included)."""
    assert text.endswith("\n\n"), text
    payloads = []
    for frame in text.split("\n\n")[:-1]:
        assert frame.startswith("data: "), frame
        payloads.append(frame.removeprefix("data: "))
    return payloads
