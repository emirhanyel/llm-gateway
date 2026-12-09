# ADR-001: OpenAI chat completions as the canonical format

**Status:** Accepted · **Date:** 2026-12-09

Temperature handling superseded by ADR-004.

## Context
The gateway sits in front of several LLM vendors whose chat APIs differ in message layout, parameters and response shape. It needs one format for its public API and for everything inside it (routing, usage accounting, logging, caching), so that providers can be swapped without touching the rest of the code.

## Decision
- The OpenAI chat completions schema (`gateway/schemas/openai.py`) is both the public API and the internal format. Requests come in as `ChatCompletionRequest`, every provider returns `ChatCompletionResponse`, and errors use OpenAI's `{"error": {...}}` shape.
- Each non-OpenAI provider translates to and from its own API at its boundary (see ADR-002).

## Alternatives considered
- **A neutral internal schema** that we design ourselves, with adapters on both sides: cleanest in theory, but it means two translations per request and a schema we must keep in step with every vendor's changes on our own.
- **The Anthropic Messages schema:** expressive (content blocks, a separate `system` field), but most client SDKs and tools speak OpenAI, so we would have to translate at the public edge as well.

## Consequences
- Drop-in for OpenAI SDK users: they change `base_url` and nothing else. The OpenAI provider is close to a pass-through.
- The Anthropic adapter must translate: `system` messages move into the top-level `system` field; `stop_reason` maps to `finish_reason` (`end_turn`/`stop_sequence` → `stop`, `max_tokens` → `length`, `tool_use` → `tool_calls`); `temperature` is 0–2 here but 0–1 at Anthropic, so it must be scaled or clamped (decided in the adapter); `max_tokens` is required by Anthropic, so a default is needed.
- Vendor-only features with no OpenAI equivalent can only be passed through as extra fields.
- Tool calling is out of scope for v1: the fields are accepted and forwarded, but not translated between vendors.
