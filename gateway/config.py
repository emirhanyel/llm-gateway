from functools import lru_cache
from typing import Literal

from pydantic import Field, RedisDsn, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"]

ALLOWED_DATABASE_SCHEMES = frozenset({"postgresql+asyncpg", "sqlite+aiosqlite"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite+aiosqlite:///./gateway.db"
    redis_url: RedisDsn
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model_prefixes: list[str] = Field(
        default_factory=lambda: ["gpt-", "o1", "o3", "o4", "chatgpt-"]
    )
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_version: str = "2023-06-01"
    anthropic_model_prefixes: list[str] = Field(default_factory=lambda: ["claude-"])
    anthropic_default_max_tokens: int = Field(default=1024, ge=1)
    log_level: LogLevel = "INFO"
    enable_fake_provider: bool = True

    @field_validator("database_url")
    @classmethod
    def _check_database_scheme(cls, value: str) -> str:
        scheme, sep, _ = value.partition("://")
        if not sep or scheme not in ALLOWED_DATABASE_SCHEMES:
            allowed = ", ".join(sorted(ALLOWED_DATABASE_SCHEMES))
            raise ValueError(f"database_url scheme must be one of: {allowed} (got {scheme!r})")
        return value

    @field_validator("openai_api_key", "anthropic_api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value: object) -> object:
        # `KEY=` in .env or `${KEY:-}` in compose yields "", which means "not configured".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def enabled_providers(self) -> dict[str, bool]:
        return {
            "openai": self.openai_api_key is not None,
            "anthropic": self.anthropic_api_key is not None,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # populated from the environment
