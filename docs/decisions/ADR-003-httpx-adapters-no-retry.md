# ADR-003: Provider adapters on plain httpx, with no retries inside them

**Status:** Accepted · **Date:** 2026-12-09

## Context
Provider adapters (ADR-002) need an HTTP client. Vendor SDKs (`openai`, `anthropic`) are convenient, but they bring their own retry loops, timeouts, connection pools and error types, and the gateway is itself the layer that owns these concerns. Retrying at more than one layer multiplies load: two SDK retries under three gateway attempts is up to 9 upstream calls per client request, which is exactly what is sent while the upstream is already rate-limiting or failing.

## Decision
- Adapters use the one shared `httpx.AsyncClient` from the app lifespan (`Limits(max_connections=100, max_keepalive_connections=20)`). Vendor SDKs stay out of runtime code; the `openai` SDK is only a dev dependency for compatibility tests.
- An adapter makes **exactly one attempt**. It classifies the outcome into `ProviderError(status_code, message, retryable, retry_after)`: 429/500/502/503/504 and transport errors are retryable, and timeouts become 504. 400/401/403/404/422 are not retryable. Retries and fallback will live in one place, the router, with a single budget per request.
- Every request carries an explicit timeout: `connect=5s, read=120s, write=10s, pool=5s`. `read` is long because a completion can take minutes to generate. `connect` and `pool` are short so a dead upstream or an exhausted pool fails fast.
- The upstream error message and `Retry-After` are kept. For 401/403 the message is replaced, because it can contain a fragment of the key. Adapters never log the key or the request body.

## Alternatives considered
- **Vendor SDKs with `max_retries=0`:** this removes the retry loop, but keeps a second pool, SDK-specific exceptions to translate, and an extra layer between us and the wire format.
- **Retry inside each adapter:** simple locally, but it hides attempts from the router and amplifies retries once fallback is added.

## Consequences
- We maintain the wire-level code ourselves: request building, error parsing and status classification. respx tests cover it.
- Vendor API changes reach us directly instead of through an SDK upgrade.
- Until the router gains retry/fallback, a retryable failure goes straight back to the client, with `Retry-After` forwarded on 429.
