from fastapi import APIRouter, Request, Response

from gateway.api.sse import SSE_HEADERS, SSEResponse
from gateway.routing.router import ProviderRegistry
from gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse, ErrorResponse

router = APIRouter(prefix="/v1", tags=["chat"])

DROPPED_PARAMS_HEADER = "x-gateway-dropped-params"


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
    responses={
        200: {"content": {"text/event-stream": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def create_chat_completion(
    body: ChatCompletionRequest, request: Request, response: Response
) -> ChatCompletionResponse | SSEResponse:
    registry: ProviderRegistry = request.app.state.registry
    provider = registry.resolve(body.model)

    if body.stream:
        # Raises (-> normal HTTP error) until the upstream stream is open and validated.
        stream = await provider.open_stream(body)
        headers = dict(SSE_HEADERS)
        if stream.dropped_params:
            headers[DROPPED_PARAMS_HEADER] = ",".join(stream.dropped_params)
        return SSEResponse(stream, include_usage=body.include_usage, headers=headers)

    completion = await provider.chat(body)
    if completion.dropped_params:
        response.headers[DROPPED_PARAMS_HEADER] = ",".join(completion.dropped_params)
    return completion
