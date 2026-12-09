"""Pure translation tests: OpenAI request -> Anthropic body, Anthropic response -> OpenAI."""

from typing import Any

import pytest

from gateway.providers.anthropic_translate import (
    KNOWN_DROPPED_PARAMS,
    from_anthropic,
    to_anthropic,
)
from gateway.providers.base import UnsupportedFeature
from gateway.schemas.openai import ChatCompletionRequest
from tests.anthropic_fixtures import message_body

USER = {"role": "user", "content": "hi"}


def req(*messages: dict[str, Any], **params: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "claude-x", "messages": list(messages) or [USER], **params}
    )


# --- messages ----------------------------------------------------------------------------


def test_minimal_request() -> None:
    body, dropped = to_anthropic(req())

    assert body == {
        "model": "claude-x",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1024,
    }
    assert dropped == []


@pytest.mark.parametrize("role", ["system", "developer"])
def test_system_like_roles_hoisted(role: str) -> None:
    body, _ = to_anthropic(req({"role": role, "content": "be brief"}, USER))

    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_multiple_system_messages_joined_wherever_they_are() -> None:
    body, _ = to_anthropic(
        req(
            {"role": "system", "content": "rule one"},
            USER,
            {"role": "developer", "content": [{"type": "text", "text": "rule two"}]},
            {"role": "assistant", "content": "ok"},
        )
    )

    assert body["system"] == "rule one\n\nrule two"
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]


def test_no_system_key_when_no_system_messages() -> None:
    body, _ = to_anthropic(req())

    assert "system" not in body


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                }
            ],
        ),
        (
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a1"},
                {"role": "assistant", "content": [{"type": "text", "text": "a2"}]},
                {"role": "user", "content": "q2"},
            ],
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}],
                },
                {"role": "user", "content": "q2"},
            ],
        ),
        (
            # a system message between two user turns does not split them
            [
                {"role": "user", "content": "a"},
                {"role": "system", "content": "s"},
                {"role": "user", "content": "b"},
            ],
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                }
            ],
        ),
    ],
    ids=["two-users", "two-assistants", "across-system"],
)
def test_consecutive_same_role_merged(
    messages: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> None:
    body, _ = to_anthropic(req(*messages))

    assert body["messages"] == expected


def test_text_parts_become_text_blocks() -> None:
    body, _ = to_anthropic(
        req(
            {
                "role": "user",
                "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
            }
        )
    )

    assert body["messages"] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
        }
    ]


def test_assistant_with_null_content_is_skipped() -> None:
    body, _ = to_anthropic(req(USER, {"role": "assistant", "content": None}))

    assert body["messages"] == [{"role": "user", "content": "hi"}]


# --- parameters --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, 1024),
        ({"max_tokens": 77}, 77),
        ({"max_completion_tokens": 55}, 55),
        ({"max_tokens": 77, "max_completion_tokens": 55}, 77),
    ],
)
def test_max_tokens(params: dict[str, Any], expected: int) -> None:
    body, dropped = to_anthropic(req(**params))

    assert body["max_tokens"] == expected
    assert dropped == []  # max_completion_tokens is consumed, not dropped


def test_default_max_tokens_is_configurable() -> None:
    body, _ = to_anthropic(req(), default_max_tokens=4096)

    assert body["max_tokens"] == 4096


@pytest.mark.parametrize(
    ("params", "expected_dropped"),
    [
        ({"temperature": 0.0}, ["temperature"]),
        ({"temperature": 0.7}, ["temperature"]),
        ({"temperature": 2.0}, ["temperature"]),
        ({"top_p": 0.9}, ["top_p"]),
        ({"temperature": 0.5, "top_p": 0.9}, ["temperature", "top_p"]),
    ],
)
def test_sampling_params_dropped_and_reported(
    params: dict[str, Any], expected_dropped: list[str]
) -> None:
    body, dropped = to_anthropic(req(**params))

    assert "temperature" not in body
    assert "top_p" not in body
    assert "top_k" not in body
    assert dropped == expected_dropped


@pytest.mark.parametrize(
    ("stop", "expected"),
    [("END", ["END"]), (["a", "b"], ["a", "b"])],
)
def test_stop_becomes_stop_sequences(stop: str | list[str], expected: list[str]) -> None:
    body, _ = to_anthropic(req(stop=stop))

    assert body["stop_sequences"] == expected
    assert "stop" not in body


def test_user_becomes_metadata_user_id() -> None:
    body, _ = to_anthropic(req(user="user-42"))

    assert body["metadata"] == {"user_id": "user-42"}
    assert "user" not in body


@pytest.mark.parametrize("n", [None, 1])
def test_n_of_one_is_fine(n: int | None) -> None:
    body, dropped = to_anthropic(req(n=n))

    assert "n" not in body
    assert dropped == []


# --- drop and report ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("seed", 7),
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("logprobs", True),
        ("top_logprobs", 3),
        ("response_format", {"type": "json_object"}),
        ("logit_bias", {"123": -100}),
        ("parallel_tool_calls", False),
        ("some_future_param", "x"),
    ],
)
def test_params_dropped_and_reported(param: str, value: Any) -> None:
    body, dropped = to_anthropic(req(**{param: value}))

    assert param not in body
    assert dropped == [param]


def test_known_drop_list_matches_spec() -> None:
    assert set(KNOWN_DROPPED_PARAMS) == {
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
        "response_format",
        "logit_bias",
        "parallel_tool_calls",
    }


def test_null_extras_are_not_reported() -> None:
    _, dropped = to_anthropic(req(seed=None))

    assert dropped == []


def test_dropped_params_in_request_order_without_duplicates() -> None:
    _, dropped = to_anthropic(
        req(
            {"role": "user", "content": "a", "name": "alice"},
            {"role": "user", "content": "b", "name": "bob"},
            temperature=1.8,
            seed=1,
            logprobs=True,
        )
    )

    assert dropped == ["messages[].name", "temperature", "seed", "logprobs"]


# --- reject ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("messages", "params", "param"),
    [
        ([USER], {"n": 2}, "n"),
        ([USER], {"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        ([USER], {"tool_choice": "auto"}, "tool_choice"),
        ([USER], {"functions": [{"name": "f"}]}, "functions"),
        ([USER], {"function_call": "auto"}, "function_call"),
        (
            [USER, {"role": "tool", "content": "42", "tool_call_id": "call_1"}],
            {},
            "messages[1].role",
        ),
        (
            [
                USER,
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function"}],
                },
            ],
            {},
            "messages[1].tool_calls",
        ),
        (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
                    ],
                }
            ],
            {},
            "messages[0].content",
        ),
        (
            [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}],
            {},
            "messages[0].content",
        ),
    ],
    ids=[
        "n>1",
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "role-tool",
        "assistant-tool_calls",
        "image_url",
        "input_audio",
    ],
)
def test_unsupported_features_rejected(
    messages: list[dict[str, Any]], params: dict[str, Any], param: str
) -> None:
    with pytest.raises(UnsupportedFeature) as exc_info:
        to_anthropic(req(*messages, **params))

    assert exc_info.value.param == param


# --- response ----------------------------------------------------------------------------


def test_response_basic_mapping() -> None:
    resp = from_anthropic(message_body("hello"), "claude-x")

    assert resp.id == "chatcmpl-msg_01TestMessage"
    assert resp.object == "chat.completion"
    assert resp.model == "claude-x"
    [choice] = resp.choices
    assert choice.index == 0
    assert choice.message.role == "assistant"
    assert choice.message.content == "hello"
    assert choice.finish_reason == "stop"


def test_response_joins_text_blocks_and_ignores_others() -> None:
    body = message_body(
        content=[
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Hello, "},
            {"type": "text", "text": "world"},
        ]
    )

    resp = from_anthropic(body, "claude-x")

    assert resp.choices[0].message.content == "Hello, world"


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("tool_use", "stop"),
        ("pause_turn", "stop"),
        ("something_new", "stop"),
    ],
)
def test_stop_reason_mapping(stop_reason: str, finish_reason: str) -> None:
    resp = from_anthropic(message_body(stop_reason=stop_reason), "claude-x")

    assert resp.choices[0].finish_reason == finish_reason


def test_usage_includes_cache_tokens_and_keeps_raw_fields() -> None:
    raw = {
        "input_tokens": 10,
        "output_tokens": 4,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 1000,
        "service_tier": "standard",
    }

    resp = from_anthropic(message_body(usage=raw), "claude-x")

    assert resp.usage.prompt_tokens == 1110
    assert resp.usage.completion_tokens == 4
    assert resp.usage.total_tokens == 1114
    assert resp.usage.model_dump() == {
        "prompt_tokens": 1110,
        "completion_tokens": 4,
        "total_tokens": 1114,
        **raw,
    }


def test_usage_with_missing_or_null_cache_fields() -> None:
    resp = from_anthropic(
        message_body(
            usage={"input_tokens": 3, "output_tokens": 2, "cache_creation_input_tokens": None}
        ),
        "claude-x",
    )

    assert resp.usage.prompt_tokens == 3
    assert "cache_creation_input_tokens" not in resp.usage.model_dump()


@pytest.mark.parametrize(
    "body",
    [{}, {"id": "x", "content": [], "usage": {}}, {"id": "x", "content": None, "usage": None}],
)
def test_malformed_response_raises_value_error(body: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="malformed"):
        from_anthropic(body, "claude-x")
