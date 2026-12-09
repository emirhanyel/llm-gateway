"""Live smoke test against the real Anthropic API. Run with: uv run pytest -m live"""

import os

import httpx
import pytest
from asgi_lifespan import LifespanManager

from gateway.main import create_app
from tests.conftest import SettingsFactory

# Read at import time: the autouse _isolate_env fixture clears GATEWAY_* before each test.
LIVE_KEY = os.environ.get("GATEWAY_ANTHROPIC_API_KEY", "")
LIVE_MODEL = os.environ.get("GATEWAY_LIVE_ANTHROPIC_MODEL", "claude-haiku-5-5")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not LIVE_KEY, reason="GATEWAY_ANTHROPIC_API_KEY not set"),
]


async def test_live_chat_completion(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings(anthropic_api_key=LIVE_KEY))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": LIVE_MODEL,
                    "messages": [
                        {"role": "system", "content": "Answer with one word."},
                        {"role": "user", "content": "Reply with the single word: pong"},
                    ],
                    # Room for thinking, which is on by default on current models.
                    "max_tokens": 512,
                },
                timeout=120,
            )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"]["content"]
    assert body["usage"]["total_tokens"] > 0
