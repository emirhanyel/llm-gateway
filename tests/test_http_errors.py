import httpx
import pytest
from fastapi import FastAPI, HTTPException


async def test_unknown_route_is_openai_404(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/embeddings", json={})

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "message": "Unknown request URL: POST /v1/embeddings",
            "type": "invalid_request_error",
            "code": "not_found",
            "param": None,
        }
    }
    assert "x-request-id" in response.headers


async def test_wrong_method_is_openai_405(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/chat/completions")

    assert response.status_code == 405
    assert response.json() == {
        "error": {
            "message": "Method GET is not allowed for /v1/chat/completions",
            "type": "invalid_request_error",
            "code": "method_not_allowed",
            "param": None,
        }
    }
    assert response.headers["allow"] == "POST"
    assert "x-request-id" in response.headers


@pytest.mark.parametrize(
    ("status", "type_"),
    [(403, "invalid_request_error"), (503, "api_error")],
)
async def test_route_http_exception_keeps_detail(
    app: FastAPI, client: httpx.AsyncClient, status: int, type_: str
) -> None:
    @app.get("/boom")
    async def boom() -> None:
        raise HTTPException(status, detail="custom detail", headers={"x-extra": "1"})

    response = await client.get("/boom")

    assert response.status_code == status
    assert response.json()["error"] == {
        "message": "custom detail",
        "type": type_,
        "code": None,
        "param": None,
    }
    assert response.headers["x-extra"] == "1"
