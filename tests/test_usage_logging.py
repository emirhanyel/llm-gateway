"""End to end: what lands in request_log for each kind of request (and what never does)."""

import json
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
import respx
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from sqlalchemy import create_engine

from gateway.db.models import Base, RequestLog
from gateway.main import create_app
from gateway.providers.fake import FakeProvider
from tests import anthropic_fixtures as ant
from tests import openai_fixtures as oai
from tests.conftest import SettingsFactory
from tests.sse_helpers import (
    TrackingStream,
    anthropic_parts,
    message_start,
    openai_parts,
    sse_response,
    text_only_events,
)

SECRET_PROMPT = "my-very-secret-prompt-text-1234"
SECRET_REPLY = "confidential-model-output-5678"
USER = [{"role": "user", "content": SECRET_PROMPT}]

EXPECTED_COLUMNS = {
    "id",
    "request_id",
    "created_at",
    "api_key_id",
    "model_requested",
    "provider",
    "upstream_model",
    "stream",
    "status",
    "http_status",
    "error_code",
    "prompt_tokens",
    "completion_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "usage_estimated",
    "cost_usd",
    "total_ms",
    "ttft_ms",
    "upstream_ms",
    "dropped_params",
}


@pytest.fixture
def upstreams() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@asynccontextmanager
async def gateway(make_settings: SettingsFactory, **overrides: Any) -> AsyncIterator[FastAPI]:
    app = create_app(
        make_settings(
            openai_api_key=oai.API_KEY,
            openai_base_url=oai.BASE_URL,
            anthropic_api_key=ant.API_KEY,
            anthropic_base_url=ant.BASE_URL,
            **overrides,
        )
    )
    async with LifespanManager(app):
        app.state.registry.register("midfail", FakeProvider(fail_mode="midstream"))
        yield app
    # Leaving the lifespan drains the usage queue into the database.


async def post(app: FastAPI, payload: dict[str, Any], **headers: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        return await client.post("/v1/chat/completions", json=payload, headers=headers)


def rows(db_path: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM request_log ORDER BY id")]


def database_bytes(db_path: Path) -> bytes:
    """Every byte SQLite wrote: the database file plus any journal/WAL next to it."""
    return b"".join(p.read_bytes() for p in db_path.parent.glob(db_path.name + "*"))


def one_row(db_path: Path) -> dict[str, Any]:
    [row] = rows(db_path)
    return row


# --- rows per outcome --------------------------------------------------------------------


async def test_non_stream_success_row(make_settings: SettingsFactory, db_path: Path) -> None:
    async with gateway(make_settings) as app:
        response = await post(
            app, {"model": "fake-echo", "messages": USER}, **{"x-request-id": "req-abc"}
        )
    usage = response.json()["usage"]

    row = one_row(db_path)
    assert row["request_id"] == "req-abc"
    assert row["model_requested"] == "fake-echo"
    assert row["provider"] == "fake"
    assert row["upstream_model"] == "fake-echo"
    assert row["stream"] == 0
    assert row["status"] == "success"
    assert row["http_status"] == 200
    assert row["error_code"] is None
    assert row["prompt_tokens"] == usage["prompt_tokens"]
    assert row["completion_tokens"] == usage["completion_tokens"]
    assert row["usage_estimated"] == 0
    # fake- prices: 1 USD / Mtok input, 2 USD / Mtok output
    expected = (
        Decimal(usage["prompt_tokens"]) + 2 * Decimal(usage["completion_tokens"])
    ) / Decimal(1_000_000)
    assert Decimal(str(row["cost_usd"])) == expected
    assert row["ttft_ms"] is None
    assert row["upstream_ms"] is not None
    assert row["total_ms"] >= row["upstream_ms"]
    assert row["created_at"]


async def test_stream_row_has_usage_without_include_usage(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    upstreams.post(f"{oai.BASE_URL}/chat/completions").mock(
        return_value=sse_response(TrackingStream(openai_parts("Hi", " there")))
    )

    async with gateway(make_settings) as app:
        response = await post(app, {"model": "gpt-4o-mini", "messages": USER, "stream": True})
    assert '"usage"' not in response.text  # the client did not ask for usage...

    row = one_row(db_path)  # ...but the log has the exact upstream numbers
    assert row["stream"] == 1
    assert row["status"] == "success"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (9, 3)
    assert row["usage_estimated"] == 0
    assert row["ttft_ms"] is not None
    assert row["upstream_model"] == "gpt-4o-mini"
    assert row["cost_usd"] is None  # placeholder price in the test pricing file: null, not 0


async def test_fake_stream_row_cost_and_dropped_params(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    upstreams.post(f"{ant.BASE_URL}/messages").mock(
        return_value=sse_response(TrackingStream(anthropic_parts(text_only_events("x"))))
    )

    async with gateway(make_settings) as app:
        await post(app, {"model": "fake-echo", "messages": USER, "stream": True})
        await post(app, {"model": ant.MODEL, "messages": USER, "stream": True, "seed": 3})

    fake, claude = rows(db_path)
    assert fake["cost_usd"] is not None and fake["usage_estimated"] == 0
    assert claude["dropped_params"] == "seed"
    assert claude["provider"] == "anthropic"


@pytest.mark.parametrize(
    ("route", "status", "body", "http_status", "error_code"),
    [
        (
            f"{oai.BASE_URL}/chat/completions",
            429,
            oai.error_body("Rate limit reached", "requests"),
            429,
            "rate_limit_exceeded",
        ),
        (
            f"{ant.BASE_URL}/messages",
            529,
            ant.error_body("overloaded_error", "Overloaded"),
            503,
            "upstream_overloaded",
        ),
    ],
    ids=["openai-429", "anthropic-529"],
)
@pytest.mark.parametrize("stream", [False, True])
async def test_provider_error_row(
    make_settings: SettingsFactory,
    db_path: Path,
    upstreams: respx.MockRouter,
    route: str,
    status: int,
    body: dict[str, Any],
    http_status: int,
    error_code: str,
    stream: bool,
) -> None:
    upstreams.post(route).respond(status, json=body)
    model = "gpt-4o-mini" if "openai" in route else ant.MODEL

    async with gateway(make_settings) as app:
        response = await post(app, {"model": model, "messages": USER, "stream": stream})
    assert response.status_code == http_status

    row = one_row(db_path)
    assert row["status"] == "error"
    assert row["stream"] == int(stream)
    assert row["http_status"] == http_status
    assert row["error_code"] == error_code
    assert row["prompt_tokens"] is None and row["cost_usd"] is None


async def test_unsupported_feature_row(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    async with gateway(make_settings) as app:
        await post(app, {"model": ant.MODEL, "messages": USER, "n": 2})

    row = one_row(db_path)
    assert (row["status"], row["http_status"], row["error_code"]) == (
        "error",
        400,
        "unsupported_parameter",
    )


async def test_mid_stream_error_row_is_estimated(
    make_settings: SettingsFactory, db_path: Path
) -> None:
    async with gateway(make_settings) as app:
        await post(app, {"model": "midfail-1", "messages": USER, "stream": True})

    row = one_row(db_path)
    assert row["status"] == "error"
    assert row["http_status"] == 502
    assert row["error_code"] == "upstream_error"
    assert row["usage_estimated"] == 1
    assert row["completion_tokens"] >= 1


async def test_unknown_model_is_not_logged(make_settings: SettingsFactory, db_path: Path) -> None:
    async with gateway(make_settings) as app:
        response = await post(app, {"model": "nope", "messages": USER})
    assert response.status_code == 404

    assert rows(db_path) == []


# --- client disconnect -------------------------------------------------------------------


async def drive_until_disconnect(app: FastAPI, payload: dict[str, Any], after: int) -> None:
    """Call the ASGI app directly and fail the server's send() after ``after`` body chunks."""
    body = json.dumps(payload).encode()
    sent = 0
    request_read = False

    async def receive() -> dict[str, Any]:
        nonlocal request_read
        if not request_read:
            request_read = True
            return {"type": "http.request", "body": body, "more_body": False}
        await anyio.sleep_forever()
        raise AssertionError  # pragma: no cover

    async def send(message: dict[str, Any]) -> None:
        nonlocal sent
        if message["type"] == "http.response.body" and message.get("body"):
            sent += 1
            if sent >= after:
                raise OSError("client went away")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"gw"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("gw", 80),
        "state": {},
    }
    with anyio.fail_after(10), suppress(Exception):
        await app(scope, receive, send)


async def test_client_disconnect_openai_is_cancelled_and_estimated(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    words = [f"word{i} " for i in range(100)]  # 6 chars each
    tracking = TrackingStream(openai_parts(*words), delay=0.002)
    upstreams.post(f"{oai.BASE_URL}/chat/completions").mock(return_value=sse_response(tracking))

    async with gateway(make_settings) as app:
        # chunks sent: role, word0, word1, word2 -> disconnect while sending word2
        await drive_until_disconnect(
            app, {"model": "gpt-4o-mini", "messages": USER, "stream": True}, after=4
        )

    assert tracking.closed
    row = one_row(db_path)
    assert row["status"] == "client_cancelled"
    assert row["http_status"] == 200
    assert row["usage_estimated"] == 1
    assert row["completion_tokens"] == max(1, (3 * len("word0 ")) // 4)
    # OpenAI sends no usage until the end: prompt tokens are estimated from the request size.
    assert row["prompt_tokens"] == len(SECRET_PROMPT) // 4
    assert row["ttft_ms"] is not None


async def test_client_disconnect_anthropic_keeps_exact_prompt_tokens(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    events = [
        message_start(input_tokens=40, cache_read=500),
        *text_only_events(*[f"w{i} " for i in range(100)])[1:],
    ]
    tracking = TrackingStream(anthropic_parts(events), delay=0.002)
    upstreams.post(f"{ant.BASE_URL}/messages").mock(return_value=sse_response(tracking))

    async with gateway(make_settings) as app:
        await drive_until_disconnect(
            app, {"model": ant.MODEL, "messages": USER, "stream": True}, after=3
        )

    row = one_row(db_path)
    assert row["status"] == "client_cancelled"
    assert row["usage_estimated"] == 1
    assert row["prompt_tokens"] == 540  # exact, from message_start (incl. cache reads)
    assert row["cache_read_tokens"] == 500
    assert row["completion_tokens"] >= 1


# --- failure isolation -------------------------------------------------------------------


async def test_database_failure_does_not_affect_responses(make_settings: SettingsFactory) -> None:
    # No tables: every usage write fails.
    async with gateway(make_settings, database_auto_create=False) as app:
        plain = await post(app, {"model": "fake-echo", "messages": USER})
        streamed = await post(app, {"model": "fake-echo", "messages": USER, "stream": True})
        recorder = app.state.usage

    assert plain.status_code == 200
    assert streamed.status_code == 200 and streamed.text.endswith("data: [DONE]\n\n")
    assert recorder.failed == 2
    assert recorder.written == 0


# --- schema ------------------------------------------------------------------------------


def test_request_log_has_no_content_columns() -> None:
    columns = {c.name for c in RequestLog.__table__.columns}

    assert columns == EXPECTED_COLUMNS
    forbidden = ("content", "message", "prompt_text", "completion_text", "body", "response")
    assert not [c for c in columns if any(word in c for word in forbidden)]


async def test_no_content_is_written_to_the_database(
    make_settings: SettingsFactory, db_path: Path, upstreams: respx.MockRouter
) -> None:
    upstreams.post(f"{oai.BASE_URL}/chat/completions").mock(
        return_value=sse_response(TrackingStream(openai_parts(SECRET_REPLY)))
    )

    async with gateway(make_settings) as app:
        await post(app, {"model": "fake-echo", "messages": USER})
        await post(app, {"model": "gpt-4o-mini", "messages": USER, "stream": True})
    assert len(rows(db_path)) == 2

    raw = database_bytes(db_path)
    assert SECRET_PROMPT.encode() not in raw
    assert SECRET_REPLY.encode() not in raw


def test_migration_matches_models(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{(tmp_path / 'migrated.db').as_posix()}"
    config = Config(str(Path(__file__).parent.parent / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False

    command.upgrade(config, "head")
    engine = create_engine(url.replace("+aiosqlite", ""))
    try:
        with engine.connect() as conn:
            context = MigrationContext.configure(conn, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
    finally:
        engine.dispose()

    command.downgrade(config, "base")
