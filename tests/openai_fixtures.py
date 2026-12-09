"""Canned OpenAI wire payloads shared by the adapter tests."""

from typing import Any

BASE_URL = "https://openai.test/v1"
API_KEY = "sk-test-not-a-real-key-123456"


def completion_body(content: str = "hi there", model: str = "gpt-4o-mini") -> dict[str, Any]:
    return {
        "id": "chatcmpl-upstream123",
        "object": "chat.completion",
        "created": 1_765_000_000,
        "model": f"{model}-2024-07-18",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "refusal": None},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 3,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "system_fingerprint": "fp_test",
        "service_tier": "default",
    }


def error_body(
    message: str, type_: str = "invalid_request_error", code: str | None = None
) -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "code": code, "param": None}}
