from collections.abc import AsyncIterator

import httpx
import openai
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from gateway.main import create_app
from gateway.providers.fake import FakeProvider
from gateway.routing.router import ProviderRegistry
from tests.conftest import SettingsFactory

USER_HI = [{"role": "user", "content": "hello there"}]


@pytest.fixture
async def started_app(app: FastAPI) -> AsyncIterator[FastAPI]:
    async with LifespanManager(app):
        yield app


@pytest.fixture
async def sdk(started_app: FastAPI) -> AsyncIterator[openai.AsyncOpenAI]:
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=started_app))
    client = openai.AsyncOpenAI(
        base_url="http://test/v1", api_key="x", http_client=http_client, max_retries=0
    )
    async with client:
        yield client


@pytest.fixture
async def raw(started_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=started_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# --- official openai SDK ---------------------------------------------------------------


async def test_sdk_chat_completion(sdk: openai.AsyncOpenAI) -> None:
    completion = await sdk.chat.completions.create(
        model="fake-echo",
        messages=[
            {"role": "system", "content": "you are a test"},
            {"role": "user", "content": "hello there"},
        ],
        temperature=0.2,
    )

    assert completion.object == "chat.completion"
    assert completion.id.startswith("chatcmpl-")
    assert completion.model == "fake-echo"
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content == "echo: hello there"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.total_tokens == (
        completion.usage.prompt_tokens + completion.usage.completion_tokens
    )


async def test_sdk_unknown_model_raises_not_found(sdk: openai.AsyncOpenAI) -> None:
    with pytest.raises(openai.NotFoundError) as exc_info:
        await sdk.chat.completions.create(model="no-such-model", messages=USER_HI)

    assert exc_info.value.code == "model_not_found"
    assert exc_info.value.param == "model"


async def test_sdk_empty_messages_raises_bad_request(sdk: openai.AsyncOpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as exc_info:
        await sdk.chat.completions.create(model="fake-echo", messages=[])

    assert exc_info.value.type == "invalid_request_error"
    assert exc_info.value.param == "messages"


async def test_sdk_rate_limit_maps_to_rate_limit_error(
    sdk: openai.AsyncOpenAI, started_app: FastAPI
) -> None:
    registry: ProviderRegistry = started_app.state.registry
    registry.register("limited", FakeProvider(fail_mode="429"))

    with pytest.raises(openai.RateLimitError):
        await sdk.chat.completions.create(model="limited-1", messages=USER_HI)


# --- wire format, headers, error mapping ---------------------------------------------


async def test_response_has_request_id(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions", json={"model": "fake-echo", "messages": USER_HI}
    )

    assert response.status_code == 200
    assert len(response.headers["x-request-id"]) == 32


async def test_incoming_request_id_is_reused(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions",
        json={"model": "fake-echo", "messages": USER_HI},
        headers={"x-request-id": "client-req-123"},
    )

    assert response.headers["x-request-id"] == "client-req-123"


async def test_malformed_incoming_request_id_is_replaced(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions",
        json={"model": "fake-echo", "messages": USER_HI},
        headers={"x-request-id": "bad id with spaces"},
    )

    assert response.headers["x-request-id"] != "bad id with spaces"


async def test_error_responses_have_request_id(raw: httpx.AsyncClient) -> None:
    response = await raw.post("/v1/chat/completions", json={"model": "nope", "messages": USER_HI})

    assert response.status_code == 404
    assert "x-request-id" in response.headers


async def test_model_not_found_body(raw: httpx.AsyncClient) -> None:
    response = await raw.post("/v1/chat/completions", json={"model": "nope", "messages": USER_HI})

    assert response.json() == {
        "error": {
            "message": "The model `nope` does not exist or is not served by this gateway.",
            "type": "invalid_request_error",
            "code": "model_not_found",
            "param": "model",
        }
    }


@pytest.mark.parametrize(
    ("payload", "param"),
    [
        ({"messages": USER_HI}, "model"),
        ({"model": "fake-echo", "messages": []}, "messages"),
        ({"model": "fake-echo", "messages": [{"role": "robot", "content": "x"}]}, None),
        ({"model": "fake-echo", "messages": USER_HI, "temperature": 5}, "temperature"),
    ],
)
async def test_validation_errors_are_openai_shaped(
    raw: httpx.AsyncClient, payload: dict[str, object], param: str | None
) -> None:
    response = await raw.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    error = response.json()["error"]
    assert set(error) == {"message", "type", "code", "param"}
    assert error["type"] == "invalid_request_error"
    if param is not None:
        assert error["param"] == param


async def test_invalid_json_is_400(raw: httpx.AsyncClient) -> None:
    response = await raw.post(
        "/v1/chat/completions",
        content=b"{not json",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    ("body", "position"),
    [(b"{not json", 1), (b'{"model": "fake-echo",}', 22)],
)
async def test_invalid_json_reports_position_not_param(
    raw: httpx.AsyncClient, body: bytes, position: int
) -> None:
    response = await raw.post(
        "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": f"Invalid JSON body at position {position}",
            "type": "invalid_request_error",
            "code": None,
            "param": None,
        }
    }


@pytest.mark.parametrize(
    ("mode", "status", "type_", "code"),
    [
        ("429", 429, "rate_limit_error", "rate_limit_exceeded"),
        ("500", 502, "api_error", "upstream_error"),
        ("timeout", 504, "api_error", "upstream_timeout"),
    ],
)
async def test_provider_errors_mapped(
    raw: httpx.AsyncClient,
    started_app: FastAPI,
    mode: str,
    status: int,
    type_: str,
    code: str,
) -> None:
    started_app.state.registry.register("broken", FakeProvider(fail_mode=mode))  # type: ignore[arg-type]

    response = await raw.post(
        "/v1/chat/completions", json={"model": "broken-1", "messages": USER_HI}
    )

    assert response.status_code == status
    error = response.json()["error"]
    assert error["type"] == type_
    assert error["code"] == code


async def test_unknown_params_are_preserved(started_app: FastAPI) -> None:
    seen = []

    class Recorder(FakeProvider):
        async def chat(self, req):  # type: ignore[no-untyped-def]
            seen.append(req)
            return await super().chat(req)

    started_app.state.registry.register("rec", Recorder())
    transport = httpx.ASGITransport(app=started_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        response = await c.post(
            "/v1/chat/completions",
            json={
                "model": "rec-1",
                "messages": [{"role": "tool", "content": "42", "tool_call_id": "call_1"}],
                "seed": 7,
                "response_format": {"type": "json_object"},
            },
        )

    assert response.status_code == 200
    [req] = seen
    dumped = req.model_dump(exclude_none=True)
    assert dumped["seed"] == 7
    assert dumped["response_format"] == {"type": "json_object"}
    assert dumped["messages"][0]["tool_call_id"] == "call_1"


async def test_fake_provider_can_be_disabled(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings(enable_fake_provider=False))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            response = await c.post(
                "/v1/chat/completions", json={"model": "fake-echo", "messages": USER_HI}
            )

    assert response.status_code == 404
