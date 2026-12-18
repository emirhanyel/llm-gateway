import logging
from pathlib import Path

import httpx
import pytest
from asgi_lifespan import LifespanManager
from pydantic import ValidationError

from gateway.config import DatabaseSettings, Settings, get_settings
from gateway.main import create_app
from tests.conftest import SettingsFactory


def test_default_database_url_is_sqlite() -> None:
    settings = Settings(_env_file=None, redis_url="redis://localhost:6379/0")  # type: ignore[call-arg]

    assert settings.database_url == "sqlite+aiosqlite:///./gateway.db"
    assert settings.database_auto_create is False


@pytest.mark.parametrize(
    "url",
    [
        "sqlite+aiosqlite:///./gateway.db",
        "sqlite+aiosqlite:///:memory:",
        "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway",
    ],
)
def test_supported_database_url_accepted(make_settings: SettingsFactory, url: str) -> None:
    assert make_settings(database_url=url).database_url == url


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://gateway:gateway@localhost:5432/gateway",
        "sqlite:///./gateway.db",
        "mysql+aiomysql://u:p@localhost/db",
        "not-a-url",
    ],
)
def test_invalid_database_scheme_rejected(make_settings: SettingsFactory, url: str) -> None:
    with pytest.raises(ValidationError, match="database_url scheme must be one of"):
        make_settings(database_url=url)


def test_api_keys_default_to_none(make_settings: SettingsFactory) -> None:
    settings = make_settings()

    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None


def test_blank_api_key_treated_as_missing(make_settings: SettingsFactory) -> None:
    settings = make_settings(openai_api_key="", anthropic_api_key="  ")

    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None


async def test_app_starts_without_api_keys(
    make_settings: SettingsFactory, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(make_settings())

    with caplog.at_level(logging.INFO, logger="gateway.main"):
        async with LifespanManager(app) as manager:
            transport = httpx.ASGITransport(app=manager.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/health")

    assert response.status_code == 200
    assert "Provider openai: disabled" in caplog.text
    assert "Provider anthropic: disabled" in caplog.text


async def test_startup_logs_enabled_provider(
    make_settings: SettingsFactory, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(make_settings(anthropic_api_key="test-key"))

    with caplog.at_level(logging.INFO, logger="gateway.main"):
        async with LifespanManager(app):
            pass

    assert "Provider anthropic: enabled" in caplog.text
    assert "Provider openai: disabled" in caplog.text


def test_tests_never_read_a_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_settings: SettingsFactory
) -> None:
    (tmp_path / ".env").write_text(
        "GATEWAY_OPENAI_BASE_URL=https://from-dotenv.test/v1\n"
        "GATEWAY_REDIS_URL=redis://from-dotenv:6379/0\n"
        "GATEWAY_DATABASE_URL=postgresql+asyncpg://from-dotenv/db\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)  # where pydantic-settings looks for ".env"

    # Control: the file is valid and would be used if .env reading were on.
    assert Settings(_env_file=".env").openai_base_url == "https://from-dotenv.test/v1"  # type: ignore[call-arg]

    # Everything tests actually use ignores it.
    assert Settings(redis_url="redis://localhost:6379/0").openai_base_url == (  # type: ignore[call-arg]
        "https://api.openai.com/v1"
    )
    assert make_settings().openai_base_url == "https://api.openai.com/v1"
    assert DatabaseSettings().database_url == "sqlite+aiosqlite:///./gateway.db"
    with pytest.raises(ValidationError, match="redis_url"):
        get_settings()  # redis_url would only come from the ignored .env
