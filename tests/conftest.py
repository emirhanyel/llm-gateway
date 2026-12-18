import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from gateway.config import DatabaseSettings, Settings, get_settings
from gateway.main import create_app

SettingsFactory = Callable[..., Settings]


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own configuration out of the tests.

    Removes GATEWAY_* environment variables and stops pydantic-settings from reading a
    .env file, for every settings class (including the one Alembic's env.py uses).
    """
    for name in list(os.environ):
        if name.startswith("GATEWAY_"):
            monkeypatch.delenv(name)
    for settings_class in (DatabaseSettings, Settings):
        monkeypatch.setitem(settings_class.model_config, "env_file", None)
    get_settings.cache_clear()


TEST_PRICING_YAML = """\
# Test prices, independent of the shipped pricing.yaml.
updated_at: "2000-01-01"
sources:
  test: https://pricing.example.test/
models:
  fake-:
    input_per_mtok: 1
    output_per_mtok: 2
    cache_read_per_mtok: "0.10"
    cache_write_per_mtok: "1.25"
  claude-:
    input_per_mtok: 3
    output_per_mtok: 15
    cache_read_per_mtok: "0.30"
    cache_write_per_mtok: "3.75"
  gpt-4o-mini:  # placeholder: price not filled in
    input_per_mtok: null
    output_per_mtok: null
"""


@pytest.fixture
def pricing_file(tmp_path: Path) -> Path:
    path = tmp_path / "pricing.yaml"
    path.write_text(TEST_PRICING_YAML, encoding="utf-8")
    return path


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "gateway.db"


@pytest.fixture
def make_settings(db_path: Path, pricing_file: Path) -> SettingsFactory:
    """Settings for tests: a fresh SQLite file per test, tables created at startup, and
    test prices instead of the shipped price list."""

    def factory(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "redis_url": "redis://localhost:6379/0",
            "database_url": f"sqlite+aiosqlite:///{db_path.as_posix()}",
            "database_auto_create": True,
            "pricing_file": pricing_file,
            "usage_flush_interval_s": 0.05,
            **overrides,
        }
        return Settings(_env_file=None, **values)

    return factory


@pytest.fixture
def settings(make_settings: SettingsFactory) -> Settings:
    return make_settings(openai_api_key="test-key")


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
