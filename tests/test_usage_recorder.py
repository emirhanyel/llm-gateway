import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from gateway.observability.usage import UsageRecord, UsageRecorder


def rec(i: int = 0) -> UsageRecord:
    return UsageRecord(
        request_id=f"req-{i}",
        created_at=datetime.now(UTC),
        model_requested="fake-echo",
        provider="fake",
        stream=False,
        status="success",
        total_ms=1,
    )


class ListWriter:
    def __init__(self) -> None:
        self.batches: list[list[UsageRecord]] = []
        self.gate: asyncio.Event | None = None

    async def __call__(self, batch: Sequence[UsageRecord]) -> None:
        if self.gate is not None:
            await self.gate.wait()
        self.batches.append(list(batch))

    @property
    def rows(self) -> list[str]:
        return [r.request_id for b in self.batches for r in b]


async def test_flushes_full_batches_immediately() -> None:
    writer = ListWriter()
    recorder = UsageRecorder(writer, batch_size=3, flush_interval_s=60)
    await recorder.start()

    for i in range(7):
        recorder.record(rec(i))
    for _ in range(20):
        await asyncio.sleep(0)

    assert [len(b) for b in writer.batches] == [3, 3]  # the 7th waits for interval/stop
    await recorder.stop()
    assert [len(b) for b in writer.batches] == [3, 3, 1]
    assert writer.rows == [f"req-{i}" for i in range(7)]


async def test_flushes_partial_batch_after_interval() -> None:
    writer = ListWriter()
    recorder = UsageRecorder(writer, batch_size=100, flush_interval_s=0.05)
    await recorder.start()

    recorder.record(rec(1))
    recorder.record(rec(2))
    await asyncio.sleep(0.3)

    assert len(writer.batches) == 1  # one batch, written before shutdown
    assert writer.rows == ["req-1", "req-2"]
    await recorder.stop()


async def test_drains_queue_on_shutdown() -> None:
    writer = ListWriter()
    recorder = UsageRecorder(writer, batch_size=2, flush_interval_s=60)
    await recorder.start()

    for i in range(5):
        recorder.record(rec(i))
    await recorder.stop()

    assert sorted(writer.rows) == [f"req-{i}" for i in range(5)]
    assert recorder.written == 5
    assert recorder.queued == 0


async def test_queue_full_drops_and_counts_with_rate_limited_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    writer = ListWriter()
    writer.gate = asyncio.Event()  # block the writer so the queue fills up
    recorder = UsageRecorder(writer, maxsize=2, batch_size=1, flush_interval_s=60)
    await recorder.start()

    recorder.record(rec(1))
    await asyncio.sleep(0.01)  # writer takes rec 1 and blocks on the gate
    with caplog.at_level(logging.WARNING):
        for i in range(2, 7):
            recorder.record(rec(i))  # 2 and 3 fit, 4-6 are dropped

    assert recorder.dropped == 3
    assert caplog.text.count("dropping records") == 1  # rate limited

    writer.gate.set()
    await recorder.stop()
    assert writer.rows == ["req-1", "req-2", "req-3"]


async def test_write_failure_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    async def broken(batch: Sequence[UsageRecord]) -> None:
        raise RuntimeError("database is down")

    recorder = UsageRecorder(broken, batch_size=1, flush_interval_s=60)
    await recorder.start()

    with caplog.at_level(logging.ERROR):
        recorder.record(rec(1))  # must not raise
        await asyncio.sleep(0.01)
        recorder.record(rec(2))
        await recorder.stop()

    assert recorder.failed == 2
    assert recorder.written == 0
    assert "failed to write" in caplog.text


async def test_records_after_stop_are_dropped() -> None:
    writer = ListWriter()
    recorder = UsageRecorder(writer)
    await recorder.start()
    await recorder.stop()

    recorder.record(rec(1))

    assert recorder.dropped == 1
    assert writer.rows == []
