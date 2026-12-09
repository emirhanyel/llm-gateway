from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from gateway.api.errors import openai_error
from gateway.routing.router import ProviderRegistry
from gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse, ErrorResponse

router = APIRouter(prefix="/v1", tags=["chat"])


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def create_chat_completion(
    body: ChatCompletionRequest, request: Request
) -> ChatCompletionResponse | JSONResponse:
    if body.stream:
        return openai_error(
            400,
            "streaming not supported yet",
            "invalid_request_error",
            code="streaming_not_supported",
            param="stream",
        )
    registry: ProviderRegistry = request.app.state.registry
    provider = registry.resolve(body.model)
    return await provider.chat(body)
