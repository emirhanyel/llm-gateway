# ADR-002: Provider protocol

**Status:** Accepted · **Date:** 2026-12-09

## Context
The gateway exposes one OpenAI-compatible API but will route to several upstreams (OpenAI, Anthropic, a fake for tests). Routing, retries and fallback must work the same way whatever the upstream, and the HTTP layer must not know about any vendor SDK.

## Decision
- Every upstream implements a `typing.Protocol` `Provider`: a `name` and `async def chat(req: ChatCompletionRequest) -> ChatCompletionResponse`. Requests and responses are always in the OpenAI wire format; each provider translates to and from its own API internally.
- Providers signal failure only by raising `ProviderError(status_code, message, retryable)`. `status_code` is the upstream status; the API layer maps it to the gateway's response (429 → 429, timeout → 504, other 5xx → 502), and `retryable` feeds the future fallback logic.
- `ProviderRegistry` maps model-name prefixes to providers (longest prefix wins) and raises `ModelNotFound` (→ 404 `model_not_found`). It is built in the app lifespan from settings.
- `ChatCompletionRequest` and `ChatMessage` use `extra="allow"`, so parameters the gateway does not model (`seed`, `tools`, `tool_call_id`, …) still reach the upstream.

## Alternatives considered
- **Abstract base class:** works too, but forces inheritance; a Protocol lets test doubles and third-party adapters conform structurally.
- **A unified client library such as LiteLLM:** less code at first, but an opaque dependency in the hot path, with its own error and retry semantics we would have to wrap anyway.
- **Pass-through raw JSON (no schemas):** maximally faithful, but no validation, and nothing for routing/usage accounting to rely on.

## Consequences
- Adding a provider means one class plus one `register()` call; the routes and error handling are unchanged.
- Each provider owns its translation layer, including vendor-specific fields we choose to support.
- Streaming is not covered yet; it will need a second method (e.g. `chat_stream`) on the protocol, recorded in its own ADR.
