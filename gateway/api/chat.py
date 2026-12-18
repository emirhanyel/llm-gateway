from fastapi import APIRouter, Request, Response

from gateway.api.errors import provider_error_response
from gateway.api.sse import SSE_HEADERS, SSEResponse
from gateway.observability.metrics import RequestMetrics
from gateway.providers.base import ProviderError, UnsupportedFeature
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
    metrics = RequestMetrics(
        recorder=request.app.state.usage,
        pricing=request.app.state.pricing,
        request_id=request.state.request_id,
        model_requested=body.model,
        stream=body.stream,
        # Only the length is kept (for estimating prompt tokens), never the text.
        prompt_chars=sum(len(m.text()) for m in body.messages),
    )
    registry: ProviderRegistry = request.app.state.registry
    provider = registry.resolve(body.model)  # unknown model: 404, not recorded
    metrics.provider = provider.name

    try:
        metrics.upstream_start()
        if body.stream:
            # Raises (-> normal HTTP error) until the upstream stream is open and validated.
            stream = await provider.open_stream(body)
        else:
            completion = await provider.chat(body)
            metrics.upstream_end()
    except (ProviderError, UnsupportedFeature) as exc:
        _record_failure(metrics, exc)
        raise

    if body.stream:
        metrics.dropped_params = stream.dropped_params
        headers = dict(SSE_HEADERS)
        if stream.dropped_params:
            headers[DROPPED_PARAMS_HEADER] = ",".join(stream.dropped_params)
        return SSEResponse(
            stream, include_usage=body.include_usage, headers=headers, metrics=metrics
        )

    metrics.usage = completion.usage
    metrics.upstream_model = completion.model
    metrics.dropped_params = completion.dropped_params
    metrics.finish("success")
    if completion.dropped_params:
        response.headers[DROPPED_PARAMS_HEADER] = ",".join(completion.dropped_params)
    return completion


def _record_failure(metrics: RequestMetrics, exc: ProviderError | UnsupportedFeature) -> None:
    if isinstance(exc, ProviderError):
        status, error = provider_error_response(exc)
        metrics.error(status, error.error.code)
    else:
        metrics.error(400, "unsupported_parameter")
    metrics.finish("error")
