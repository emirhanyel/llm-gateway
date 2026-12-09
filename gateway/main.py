import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from gateway.api import chat, health
from gateway.api.errors import register_exception_handlers
from gateway.api.request_id import RequestIdMiddleware
from gateway.config import Settings, get_settings
from gateway.providers.fake import FakeProvider
from gateway.routing.router import ProviderRegistry

logger = logging.getLogger(__name__)

HTTP_TIMEOUT = httpx.Timeout(30.0, connect=5.0)


def _log_providers(settings: Settings) -> None:
    for provider, enabled in settings.enabled_providers.items():
        if enabled:
            logger.info("Provider %s: enabled", provider)
        else:
            logger.warning("Provider %s: disabled (no API key configured)", provider)


def build_registry(settings: Settings) -> ProviderRegistry:
    registry = ProviderRegistry()
    if settings.enable_fake_provider:
        registry.register("fake", FakeProvider())
    return registry


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _log_providers(settings)
        app.state.registry = build_registry(settings)
        logger.info("Model prefixes served: %s", app.state.registry.prefixes or "none")
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            app.state.http_client = client
            yield

    app = FastAPI(title="llm-gateway", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    return app
