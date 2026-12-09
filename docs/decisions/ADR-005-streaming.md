# ADR-005: Streaming (SSE)

**Status:** Accepted · **Date:** 2026-12-09

## Context
Clients send `stream: true` and expect OpenAI-style server-sent events: `chat.completion.chunk` objects, then `data: [DONE]`. Once the gateway sends `200` and the first byte, it can no longer change the status code. So when and how an upstream failure is detected decides what the client sees, and whether a later fallback layer could still try another provider. Streams also hold an upstream connection open for a long time, and clients often leave early.

## Decision
- **Open before yielding.** The protocol method is `Provider.open_stream(req) -> ChunkStream`. It connects, checks the upstream status, and reads until the first chunk exists (for Anthropic that is normally `message_start`) *before* it returns. Any failure up to that point raises `ProviderError` or `UnsupportedFeature` and becomes a normal JSON error with the usual status and `Retry-After`, so a router can still fall back. This covers HTTP 429/529/5xx, connect errors and timeouts, an error event sent as the first event, and an empty or non-SSE body.
- **Mid-stream errors.** After the first byte, a `ProviderError` becomes one `data: {"error": {...}}` event in the same OpenAI error shape and mapping as the HTTP path. The stream then ends **without** `[DONE]`, so clients can tell it was cut short. The OpenAI SDK raises `APIError` on such an event.
- **Always request usage upstream.** OpenAI is always sent `stream_options.include_usage: true`, and the fake and Anthropic adapters always produce a final usage-only chunk. Usage is needed for accounting whatever the client asked for. The API layer forwards that chunk only when the client set `stream_options.include_usage`.
- **Anthropic** events go through a pure, stateful `StreamTranslator`:
  - `message_start` produces the role chunk and records the input and cache tokens.
  - `text_delta` produces content.
  - Thinking, signature and tool-input deltas are ignored.
  - `message_delta` produces `finish_reason` and the output tokens.
  - `message_stop` produces the usage chunk.
  - An `error` event raises.
- **Disconnects.** Adapters open upstream with `async with client.stream(...)`, held in an exit stack that `ChunkStream.aclose()` closes. Starlette does not close a response's body iterator when the client goes away (a failed `send` on ASGI 2.4, `http.disconnect` before that), and never starts it if the client leaves before the first byte. `SSEResponse` therefore closes both the SSE generator and the provider stream in a `finally`, shielded from cancellation, so the upstream connection is released at once and no further upstream tokens are read.
- Responses carry `Cache-Control: no-cache` and `X-Accel-Buffering: no` (so proxies don't buffer), plus `x-request-id` and `x-gateway-dropped-params`.

## Alternatives considered
- **An async generator that connects on first iteration:** simpler, but the connection then happens after `200` is sent, so every upstream failure turns into a mid-stream error.
- **Buffer the whole upstream response, then replay it:** errors would always be clean, but time to first token would be lost, which is the reason to stream.
- **Forward usage only when the client asks:** saves one small chunk, but leaves the gateway blind to token usage on most streams.

## Consequences
- Failover can be added in the router for pre-stream failures without touching adapters. Mid-stream failures cannot be retried transparently.
- Each streaming adapter must honour the open-before-yield contract and close its upstream in `aclose()`. Tests check both for every provider.
- Read timeouts (120 s) apply between events, not to the whole stream, so long generations are not cut off.
