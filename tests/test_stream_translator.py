"""StreamTranslator against recorded Anthropic event sequences (pure, no HTTP)."""

from typing import Any

import pytest

from gateway.providers.anthropic_translate import StreamTranslator
from gateway.providers.base import ProviderError
from gateway.schemas.openai import ChatCompletionChunk
from tests.sse_helpers import (
    anthropic_error,
    message_end,
    message_start,
    text_block,
    text_only_events,
    thinking_block,
)


def run(events: list[tuple[str, dict[str, Any]]]) -> list[ChatCompletionChunk]:
    translator = StreamTranslator("claude-x")
    chunks: list[ChatCompletionChunk] = []
    for name, data in events:
        chunks += translator.feed(name, {"type": name, **data})
    return chunks


def content(chunks: list[ChatCompletionChunk]) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


def test_text_only_sequence() -> None:
    chunks = run(text_only_events("Hello", ", ", "world"))

    # role, 3 content deltas, finish, usage
    assert len(chunks) == 6
    role, *deltas, finish, usage = chunks
    assert role.choices[0].delta.role == "assistant"
    assert [d.choices[0].delta.content for d in deltas] == ["Hello", ", ", "world"]
    assert finish.choices[0].finish_reason == "stop"
    assert finish.choices[0].delta.content is None
    assert usage.is_usage_only
    assert usage.usage is not None
    assert (usage.usage.prompt_tokens, usage.usage.completion_tokens) == (12, 6)
    assert usage.usage.total_tokens == 18


def test_all_chunks_share_id_model_and_created() -> None:
    chunks = run(text_only_events("a", "b"))

    assert {c.id for c in chunks} == {"chatcmpl-msg_01Stream"}
    assert {c.model for c in chunks} == {"claude-x"}
    assert len({c.created for c in chunks}) == 1
    assert {c.object for c in chunks} == {"chat.completion.chunk"}


def test_thinking_and_signature_deltas_ignored() -> None:
    events = [
        message_start(),
        *thinking_block(0),
        *text_block(1, "The answer", " is 4."),
        *message_end(),
    ]

    chunks = run(events)

    assert content(chunks) == "The answer is 4."
    assert len(chunks) == 5  # role, 2 text, finish, usage


def test_input_json_delta_ignored() -> None:
    events = [
        message_start(),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a":'}},
        ),
        *message_end(),
    ]

    assert content(run(events)) == ""


def test_cache_tokens_count_as_prompt_tokens() -> None:
    events = [
        message_start(input_tokens=5, cache_creation=100, cache_read=1000),
        *text_block(0, "hi"),
        *message_end(output_tokens=2),
    ]

    usage = run(events)[-1].usage

    assert usage is not None
    assert usage.prompt_tokens == 1105
    assert usage.completion_tokens == 2
    assert usage.total_tokens == 1107
    extras = usage.model_dump()
    assert extras["cache_read_input_tokens"] == 1000
    assert extras["cache_creation_input_tokens"] == 100
    assert extras["output_tokens"] == 2  # message_delta's cumulative count wins


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("tool_use", "stop"),
    ],
)
def test_finish_reason(stop_reason: str, finish_reason: str) -> None:
    chunks = run([message_start(), *text_block(0, "x"), *message_end(stop_reason=stop_reason)])

    assert chunks[-2].choices[0].finish_reason == finish_reason


@pytest.mark.parametrize(
    ("error_type", "status", "retryable"),
    [
        ("overloaded_error", 529, True),
        ("rate_limit_error", 429, True),
        ("api_error", 500, True),
        ("invalid_request_error", 400, False),
        ("something_new", 500, True),
    ],
)
def test_error_event_raises_provider_error(error_type: str, status: int, retryable: bool) -> None:
    translator = StreamTranslator("claude-x")
    name, data = message_start()
    translator.feed(name, data)
    translator.feed(
        "content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}
    )

    name, data = anthropic_error(error_type, "boom")
    with pytest.raises(ProviderError) as exc_info:
        translator.feed(name, data)

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is retryable
    assert exc_info.value.message == "boom"
    assert exc_info.value.code == error_type


@pytest.mark.parametrize(
    "event", ["ping", "content_block_start", "content_block_stop", "future_event"]
)
def test_other_events_produce_nothing(event: str) -> None:
    assert StreamTranslator("claude-x").feed(event, {"type": event, "index": 0}) == []


def test_malformed_event_is_value_error() -> None:
    with pytest.raises(ValueError, match="malformed"):
        StreamTranslator("claude-x").feed("message_start", {"type": "message_start"})
