import asyncio

import pytest

from gateway.providers.base import Provider, ProviderError
from gateway.providers.fake import FakeProvider, count_tokens
from gateway.schemas.openai import ChatCompletionRequest


def make_request(*messages: dict[str, object], model: str = "fake-echo") -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({"model": model, "messages": list(messages)})


def test_satisfies_provider_protocol() -> None:
    assert isinstance(FakeProvider(), Provider)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 1), ("abc", 1), ("abcd", 1), ("abcdefgh", 2), ("x" * 41, 10)],
)
def test_count_tokens(text: str, expected: int) -> None:
    assert count_tokens(text) == expected


async def test_echoes_last_user_message() -> None:
    req = make_request(
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "echo: first"},
        {"role": "user", "content": "hello world"},
    )

    resp = await FakeProvider().chat(req)

    assert resp.model == "fake-echo"
    assert resp.object == "chat.completion"
    assert resp.id.startswith("chatcmpl-") and len(resp.id) == len("chatcmpl-") + 32
    [choice] = resp.choices
    assert choice.index == 0
    assert choice.finish_reason == "stop"
    assert choice.message.role == "assistant"
    assert choice.message.content == "echo: hello world"


async def test_usage_is_deterministic() -> None:
    req = make_request({"role": "system", "content": "abcd"}, {"role": "user", "content": "hello"})

    first = await FakeProvider().chat(req)
    second = await FakeProvider().chat(req)

    # prompt text "abcdhello" (9 chars) -> 2 tokens; reply "echo: hello" (11 chars) -> 2 tokens
    assert first.usage.model_dump() == {
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "total_tokens": 4,
    }
    assert first.choices == second.choices
    assert first.usage == second.usage


async def test_multipart_content_uses_text_parts() -> None:
    req = make_request(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look "},
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
                {"type": "text", "text": "here"},
            ],
        }
    )

    resp = await FakeProvider().chat(req)

    assert resp.choices[0].message.content == "echo: look here"


async def test_no_user_message_echoes_empty() -> None:
    resp = await FakeProvider().chat(make_request({"role": "system", "content": "only system"}))

    assert resp.choices[0].message.content == "echo: "


@pytest.mark.parametrize(
    ("mode", "status"),
    [("timeout", 504), ("500", 500), ("429", 429)],
)
async def test_fail_modes(mode: str, status: int) -> None:
    provider = FakeProvider(fail_mode=mode)  # type: ignore[arg-type]

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(make_request({"role": "user", "content": "hi"}))

    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is True
    assert exc_info.value.provider == "fake"


async def test_latency_is_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await FakeProvider(latency_ms=250).chat(make_request({"role": "user", "content": "hi"}))

    assert slept == [0.25]


def test_negative_latency_rejected() -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        FakeProvider(latency_ms=-1)
