import httpx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI


async def test_health(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_lifespan_manages_shared_http_client(app: FastAPI) -> None:
    async with LifespanManager(app):
        http_client = app.state.http_client
        assert isinstance(http_client, httpx.AsyncClient)
        assert not http_client.is_closed

    assert http_client.is_closed
