import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from gateway.api import chat, health
from gateway.api.errors import register_exception_handlers
from gateway.api.request_id import RequestIdMiddleware
from gateway.config import Settings, get_settings
from gateway.db.engine import create_all, make_engine
from gateway.observability.pricing import PriceTable
from gateway.observability.usage import UsageRecorder, engine_writer
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.fake import FakeProvider
from gateway.providers.openai import OpenAIProvider
from gateway.routing.router import ProviderRegistry

logger = logging.getLogger(__name__)

# Adapters pass their own per-request timeouts; this is only the fallback.
HTTP_TIMEOUT = httpx.Timeout(30.0, connect=5.0)
HTTP_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=20)


def _log_providers(settings: Settings) -> None:
    for provider, enabled in settings.enabled_providers.items():
        if enabled:
            logger.info("Provider %s: enabled", provider)
        else:
            logger.warning("Provider %s: disabled (no API key configured)", provider)


def build_registry(settings: Settings, http_client: httpx.AsyncClient) -> ProviderRegistry:
    registry = ProviderRegistry()
    if settings.enable_fake_provider:
        registry.register("fake", FakeProvider())
    if settings.openai_api_key is not None:
        openai = OpenAIProvider(http_client, settings.openai_api_key, settings.openai_base_url)
        for prefix in settings.openai_model_prefixes:
            registry.register(prefix, openai)
    if settings.anthropic_api_key is not None:
        anthropic = AnthropicProvider(
            http_client,
            settings.anthropic_api_key,
            settings.anthropic_base_url,
            version=settings.anthropic_version,
            default_max_tokens=settings.anthropic_default_max_tokens,
        )
        for prefix in settings.anthropic_model_prefixes:
            registry.register(prefix, anthropic)
    return registry


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _log_providers(settings)
        app.state.pricing = PriceTable.load(settings.pricing_file)
        engine = make_engine(settings.database_url)
        if settings.database_auto_create:
            await create_all(engine)
        recorder = UsageRecorder(
            engine_writer(engine),
            maxsize=settings.usage_queue_maxsize,
            flush_interval_s=settings.usage_flush_interval_s,
            batch_size=settings.usage_batch_size,
        )
        app.state.db_engine = engine
        app.state.usage = recorder
        await recorder.start()
        try:
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, limits=HTTP_LIMITS) as client:
                app.state.http_client = client
                app.state.registry = build_registry(settings, client)
                logger.info("Model prefixes served: %s", app.state.registry.prefixes or "none")
                yield
        finally:
            await recorder.stop()  # drain queued usage before the engine goes away
            await engine.dispose()

    app = FastAPI(title="llm-gateway", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    return app
