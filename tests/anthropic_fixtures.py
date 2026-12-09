"""Canned Anthropic Messages wire payloads shared by the adapter tests."""

from typing import Any

BASE_URL = "https://anthropic.test/v1"
API_KEY = "sk-ant-test-not-a-real-key-123456"
MODEL = "claude-haiku-5-5"


def message_body(
    text: str = "hi there",
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    content: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_01TestMessage",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content if content is not None else [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage
        if usage is not None
        else {
            "input_tokens": 10,
            "output_tokens": 4,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def error_body(type_: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": type_, "message": message}}
