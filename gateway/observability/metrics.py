"""Per-request timing and usage bookkeeping for the chat route (ADR-006)."""

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from gateway.observability.pricing import PriceTable
from gateway.observability.usage import Status, UsageRecord, UsageRecorder
from gateway.schemas.openai import ChatCompletionChunk, Usage

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4


def estimate_tokens(chars: int) -> int:
    """Same heuristic as the fake provider: ~4 characters per token, at least 1 if any."""
    return max(1, chars // CHARS_PER_TOKEN) if chars > 0 else 0


def cache_tokens(usage: Usage) -> tuple[int, int]:
    """(cache_read, cache_write) from either provider's usage extras."""
    extra: dict[str, Any] = usage.model_extra or {}
    read = extra.get("cache_read_input_tokens")
    write = extra.get("cache_creation_input_tokens")
    details = extra.get("prompt_tokens_details")
    if read is None and isinstance(details, dict):
        read = details.get("cached_tokens")
    return int(read or 0), int(write or 0)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


@dataclass
class RequestMetrics:
    """Collects what one request did; ``finish()`` turns it into exactly one UsageRecord."""

    recorder: UsageRecorder
    pricing: PriceTable
    request_id: str
    model_requested: str
    stream: bool
    prompt_chars: int
    api_key_id: str | None = None

    provider: str | None = None
    upstream_model: str | None = None
    usage: Usage | None = None
    partial_usage: Usage | None = None  # e.g. Anthropic prompt tokens from message_start
    chars_streamed: int = 0
    dropped_params: list[str] = field(default_factory=list)
    http_status: int | None = None
    error_code: str | None = None

    _started: float = field(default_factory=time.perf_counter)
    _upstream_started: float | None = None
    _upstream_ms: int | None = None
    _ttft_ms: int | None = None
    _finished: bool = False

    def upstream_start(self) -> None:
        self._upstream_started = time.perf_counter()

    def upstream_end(self) -> None:
        if self._upstream_started is not None and self._upstream_ms is None:
            self._upstream_ms = _ms(time.perf_counter() - self._upstream_started)

    def observe_chunk(self, chunk: ChatCompletionChunk) -> None:
        if self.upstream_model is None:
            self.upstream_model = chunk.model
        if chunk.usage is not None:
            self.usage = chunk.usage
        for choice in chunk.choices:
            text = choice.delta.content
            if text:
                if self._ttft_ms is None:
                    self._ttft_ms = _ms(time.perf_counter() - self._started)
                self.chars_streamed += len(text)

    def error(self, http_status: int, error_code: str | None) -> None:
        self.http_status, self.error_code = http_status, error_code

    def finish(self, status: Status) -> None:
        """Record once; later calls are ignored. Never raises."""
        if self._finished or self.provider is None:
            return
        self._finished = True
        try:
            self.upstream_end()
            self.recorder.record(self._build(status))
        except Exception:
            logger.exception("failed to build usage record for %s", self.request_id)

    def _build(self, status: Status) -> UsageRecord:
        prompt_tokens = completion_tokens = cache_read = cache_write = None
        estimated = False
        if self.usage is not None:
            prompt_tokens, completion_tokens = (
                self.usage.prompt_tokens,
                self.usage.completion_tokens,
            )
            cache_read, cache_write = cache_tokens(self.usage)
        elif self.stream and (status != "error" or self.chars_streamed):
            # Stream ended without final usage (client left, or failed mid-way): estimate.
            estimated = True
            completion_tokens = estimate_tokens(self.chars_streamed)
            if self.partial_usage is not None:
                prompt_tokens = self.partial_usage.prompt_tokens
                cache_read, cache_write = cache_tokens(self.partial_usage)
            else:
                prompt_tokens = estimate_tokens(self.prompt_chars)

        cost = None
        if prompt_tokens is not None and completion_tokens is not None:
            cost = self.pricing.cost(
                self.upstream_model or self.model_requested,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_read_tokens=cache_read or 0,
                cache_write_tokens=cache_write or 0,
            )

        assert self.provider is not None
        return UsageRecord(
            request_id=self.request_id,
            created_at=datetime.now(UTC),
            api_key_id=self.api_key_id,
            model_requested=self.model_requested,
            provider=self.provider,
            upstream_model=self.upstream_model,
            stream=self.stream,
            status=status,
            # Streams that were cancelled had already been answered with 200.
            http_status=self.http_status if self.http_status is not None else 200,
            error_code=self.error_code,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            usage_estimated=estimated,
            cost_usd=cost,
            total_ms=_ms(time.perf_counter() - self._started),
            ttft_ms=self._ttft_ms if self.stream else None,
            upstream_ms=self._upstream_ms,
            dropped_params=",".join(self.dropped_params) or None,
        )
