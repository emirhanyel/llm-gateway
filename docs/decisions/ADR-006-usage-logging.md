# ADR-006: Request, usage and cost logging

**Status:** Accepted · **Date:** 2026-12-09

## Context
The gateway needs per-request records of who used which model, how many tokens, what it cost, how long it took and how it ended. These records feed billing, quotas (step 6) and debugging. Recording must not slow requests down or break them. The records must not become a second copy of users' prompts.

## Decision
- **Metadata only.** `request_log` holds IDs, model and provider names, status, token counts, cost, timings and dropped parameter names. It **never** holds prompt or completion text. The route keeps only the *length* of the prompt, to estimate tokens. Tests check the column list and scan the SQLite file for a known prompt and reply.
- **Scope.** One row per request that reached a provider: success, provider error (with the mapped `http_status`/`error_code`), unsupported parameter, and `client_cancelled`. Unknown models and validation errors (404/400 before routing) are not logged. A mid-stream error is stored with the status the error event maps to (e.g. 502), not the 200 already sent.
- **Decimal, cost at write time.** Prices live in `pricing.yaml` (USD per million tokens) and are parsed as `Decimal` from their literal text. Lookup is by exact name, then longest prefix. Cost is computed when the row is recorded, rounded half-up to 8 places, and stored. Later price changes therefore don't rewrite history, and reports need no join. An unknown or placeholder price gives `cost_usd = NULL` and a warning once per model, never `0`, so missing prices stay visible. Cache read and write tokens use their own rates when listed, otherwise the input rate.
- **In-process queue.** `UsageRecorder.record()` puts the row on a bounded queue (`usage_queue_maxsize`, default 10,000) without blocking. One writer task inserts batches of up to 100 rows, at least once a second, in a single multi-row `INSERT`. When the queue is full the row is dropped and counted, with a warning at most once a minute. Write errors are logged and counted. Neither ever reaches a client response. Shutdown stops intake and drains the queue.
- **Estimation for streams without final usage.** This covers a client disconnect or a mid-stream error. `completion_tokens = chars_streamed // 4` (at least 1 if anything was streamed) and `usage_estimated = true`. Prompt tokens stay exact when the provider sent them early (Anthropic `message_start`, cache tokens included); otherwise they are estimated the same way from the request text length. Upstream usage is always requested (ADR-005), so completed streams log exact numbers even when the client did not ask for usage.
- **Schema** comes from Alembic migrations (async `env.py`); Compose runs `alembic upgrade head` before uvicorn. `database_auto_create` (tests, quick local runs) uses `metadata.create_all` instead. A test checks the migration matches the models.

## Alternatives considered
- **Write synchronously in the request:** simple and durable, but database latency and outages would land on every request.
- **External queue (Redis stream, Kafka) or log shipping:** durable across crashes and horizontally scalable, but a new moving part before we need one. The `UsageRecord`/writer boundary makes it a drop-in later.
- **Compute cost at read time:** always uses current prices, but historical costs would change whenever a price changes, and every report would need the price table.
- **Floats for money:** rejected, because binary rounding errors accumulate across many small amounts.

## Consequences
- **Durability limit:** rows waiting in memory (up to about 1 second or 100 rows, plus anything backed up during a database outage) are lost if the process crashes or is killed. Rows are also dropped under sustained overload once the queue is full. `dropped` and `failed` counters exist; they are not exported yet. These records are good for analytics and quotas, but not yet for invoicing.
- Estimated rows are flagged (`usage_estimated`), so reports can treat them separately.
- Real model prices must be filled into `pricing.yaml` from the official pages. Until then those rows have `cost_usd = NULL`.
