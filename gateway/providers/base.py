from typing import Protocol, runtime_checkable

from gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """An upstream provider failed.

    ``status_code`` is the status the provider returned (or a synthetic one, e.g. 504 for a
    timeout). The API layer maps it to the gateway's response; ``retryable`` tells the
    future router/fallback layer whether trying again (or elsewhere) can help.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        retryable: bool,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.retryable = retryable
        self.provider = provider


@runtime_checkable
class Provider(Protocol):
    name: str

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse: ...
