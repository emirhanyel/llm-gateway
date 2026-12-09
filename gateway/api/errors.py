"""OpenAI-format error responses and the exception handlers that produce them."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from gateway.providers.base import ProviderError, UnsupportedFeature
from gateway.routing.router import ModelNotFound
from gateway.schemas.openai import ErrorDetail, ErrorResponse


def openai_error(
    status_code: int,
    message: str,
    type_: str,
    *,
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(message=message, type=type_, code=code, param=param))
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


# Upstream 4xx that describe the client's own request and can be passed through as-is.
_PASSTHROUGH_CLIENT_ERRORS = frozenset({400, 404, 413, 422})


async def _model_not_found(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ModelNotFound)
    return openai_error(
        404, str(exc), "invalid_request_error", code="model_not_found", param="model"
    )


def provider_error_response(exc: ProviderError) -> tuple[int, ErrorResponse]:
    """Map a ProviderError to the gateway's status and OpenAI-format error body."""

    def body(type_: str, code: str | None, param: str | None = None) -> ErrorResponse:
        return ErrorResponse(
            error=ErrorDetail(message=exc.message, type=type_, code=code, param=param)
        )

    status = exc.status_code
    if status == 429:
        return 429, body("rate_limit_error", "rate_limit_exceeded")
    if status == 529:  # Anthropic "overloaded"
        return 503, body("api_error", "upstream_overloaded")
    if status in (408, 504):
        return 504, body("api_error", "upstream_timeout")
    if status in _PASSTHROUGH_CLIENT_ERRORS:
        return status, body("invalid_request_error", exc.code or "upstream_error", exc.param)
    # Upstream 5xx, connection failures, or 401/403 etc. that are the gateway's problem
    # rather than the client's.
    return 502, body("api_error", "upstream_error")


async def _provider_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ProviderError)
    status, body = provider_error_response(exc)
    headers = {"Retry-After": exc.retry_after} if exc.retry_after and status != 504 else None
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


async def _unsupported_feature(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, UnsupportedFeature)
    return openai_error(
        400, exc.message, "invalid_request_error", code="unsupported_parameter", param=exc.param
    )


def _loc_to_param(loc: tuple[int | str, ...]) -> str | None:
    parts = [str(p) for p in loc if p != "body"]
    return ".".join(parts) or None


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    first = errors[0] if errors else {}
    if first.get("type") == "json_invalid":
        # FastAPI puts the character offset in loc ("body", <pos>); it is not a parameter.
        position = first.get("loc", ())[-1:]
        message = "Invalid JSON body"
        if position and isinstance(position[0], int):
            message += f" at position {position[0]}"
        return openai_error(400, message, "invalid_request_error", param=None)
    param = _loc_to_param(tuple(first.get("loc", ())))
    message = first.get("msg", "Invalid request")
    if param:
        message = f"{param}: {message}"
    if len(errors) > 1:
        message += f" (and {len(errors) - 1} more error(s))"
    return openai_error(400, message, "invalid_request_error", param=param)


_HTTP_ERROR_CODES = {404: "not_found", 405: "method_not_allowed"}


async def _http_exception(request: Request, exc: Exception) -> JSONResponse:
    """Routing errors (unknown URL, wrong method) and any HTTPException raised by a route."""
    assert isinstance(exc, StarletteHTTPException)
    status = exc.status_code
    if status == 404 and exc.detail == "Not Found":
        message = f"Unknown request URL: {request.method} {request.url.path}"
    elif status == 405 and exc.detail == "Method Not Allowed":
        message = f"Method {request.method} is not allowed for {request.url.path}"
    else:
        message = str(exc.detail)
    return openai_error(
        status,
        message,
        "api_error" if status >= 500 else "invalid_request_error",
        code=_HTTP_ERROR_CODES.get(status),
        headers=exc.headers,  # keeps e.g. the Allow header on 405
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, _http_exception)
    app.add_exception_handler(ModelNotFound, _model_not_found)
    app.add_exception_handler(ProviderError, _provider_error)
    app.add_exception_handler(UnsupportedFeature, _unsupported_feature)
    app.add_exception_handler(RequestValidationError, _validation_error)
