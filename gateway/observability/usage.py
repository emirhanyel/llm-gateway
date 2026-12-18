"""Usage records and the background writer that batches them into request_log (ADR-006)."""

import asyncio
import dataclasses
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from gateway.db.models import RequestLog

logger = logging.getLogger(__name__)

Status = Literal["success", "error", "client_cancelled"]
DROP_WARNING_INTERVAL_S = 60.0


@dataclass(frozen=True)
class UsageRecord:
    """One request_log row. Metadata only: there is deliberately no content field."""

    request_id: str
    created_at: datetime
    model_requested: str
    provider: str
    stream: bool
    status: Status
    total_ms: int
    api_key_id: str | None = None
    upstream_model: str | None = None
    http_status: int | None = None
    error_code: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    usage_estimated: bool = False
    cost_usd: Decimal | None = None
    ttft_ms: int | None = None
    upstream_ms: int | None = None
    dropped_params: str | None = None


BatchWriter = Callable[[Sequence[UsageRecord]], Awaitable[None]]


def engine_writer(engine: AsyncEngine) -> BatchWriter:
    """Write a batch with one multi-row INSERT in one transaction."""

    async def write(batch: Sequence[UsageRecord]) -> None:
        async with engine.begin() as conn:
            await conn.execute(insert(RequestLog), [dataclasses.asdict(r) for r in batch])

    return write


_STOP = object()


class UsageRecorder:
    """Bounded in-process queue + one writer task.

    ``record()`` never blocks and never raises: when the queue is full the record is dropped
    and counted. The writer flushes every ``flush_interval_s`` or ``batch_size`` rows,
    whichever comes first; ``stop()`` drains what is queued. Write failures are logged and
    counted, never propagated, so they cannot affect client responses.
    """

    def __init__(
        self,
        writer: BatchWriter,
        *,
        maxsize: int = 10_000,
        flush_interval_s: float = 1.0,
        batch_size: int = 100,
    ) -> None:
        self._writer = writer
        self._maxsize = maxsize
        self._flush_interval_s = flush_interval_s
        self._batch_size = batch_size
        # Unbounded internally so the stop sentinel always fits; record() enforces maxsize.
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._accepting = False
        self._last_drop_warning = float("-inf")
        self.dropped = 0
        self.written = 0
        self.failed = 0

    @property
    def queued(self) -> int:
        return self._queue.qsize()

    async def start(self) -> None:
        if self._task is None:
            self._accepting = True
            self._task = asyncio.create_task(self._run(), name="usage-recorder")

    async def stop(self) -> None:
        """Stop accepting records, write everything already queued, then return."""
        if self._task is None:
            return
        self._accepting = False
        self._queue.put_nowait(_STOP)
        await self._task
        self._task = None

    def record(self, record: UsageRecord) -> None:
        try:
            if not self._accepting or self._queue.qsize() >= self._maxsize:
                self._drop()
                return
            self._queue.put_nowait(record)
        except Exception:  # never let bookkeeping break a request
            logger.exception("failed to enqueue usage record")

    def _drop(self) -> None:
        self.dropped += 1
        now = time.monotonic()
        if now - self._last_drop_warning >= DROP_WARNING_INTERVAL_S:
            self._last_drop_warning = now
            logger.warning(
                "usage queue full or closed; dropping records (%d dropped so far)", self.dropped
            )

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        batch: list[UsageRecord] = []
        deadline: float | None = None
        while True:
            timeout = None if deadline is None else max(deadline - loop.time(), 0.0)
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout)
            except TimeoutError:
                item = None

            if item is _STOP:
                batch.extend(self._drain())
                for start in range(0, len(batch), self._batch_size):
                    await self._write(batch[start : start + self._batch_size])
                return
            if item is not None:
                batch.append(item)
                if deadline is None:
                    deadline = loop.time() + self._flush_interval_s
            if batch and (len(batch) >= self._batch_size or loop.time() >= (deadline or 0)):
                await self._write(batch)
                batch, deadline = [], None

    def _drain(self) -> list[UsageRecord]:
        items = []
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item is not _STOP:
                items.append(item)
        return items

    async def _write(self, batch: list[UsageRecord]) -> None:
        try:
            await self._writer(batch)
            self.written += len(batch)
        except Exception:
            self.failed += len(batch)
            logger.exception("failed to write %d usage records; they are lost", len(batch))
