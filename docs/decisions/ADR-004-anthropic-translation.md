# ADR-004: Anthropic translation layer and the reject-vs-drop policy

**Status:** Accepted · **Date:** 2026-12-09

## Context
ADR-001 makes the OpenAI chat completions schema the gateway's format, so serving `claude-*` models means translating every request into the Anthropic Messages API and every response back. The two APIs do not line up exactly. Some OpenAI parameters have a direct equivalent. Some have no equivalent but are harmless to ignore. Others cannot be honoured at all without changing what the caller gets back. The translation also has to be easy to test exhaustively, because it is where silent behaviour changes would hide.

## Decision
- **The translation is pure.** `gateway/providers/anthropic_translate.py` holds only `to_anthropic(req) -> (body, dropped)` and `from_anthropic(resp, model)`, with no I/O. `AnthropicProvider` handles HTTP, headers and error classification (ADR-003), and calls the translator in between.
- **Translate** what maps:
  - `system`/`developer` messages are joined into the top-level `system`.
  - Consecutive same-role messages are merged, and text parts become text blocks.
  - `max_tokens` comes from `max_tokens`, then `max_completion_tokens`, then a configured default.
  - `stop` becomes `stop_sequences`, and `user` becomes `metadata.user_id`.
  - On the way back, `stop_reason` maps to `finish_reason`, and `prompt_tokens` includes cache creation and cache read tokens.
- **Reject** with a 400 `unsupported_parameter` when ignoring a parameter would change the result's shape or meaning: `n > 1`, `tools`/`tool_choice`/`functions`/`function_call`, `role: "tool"` and assistant `tool_calls`, and non-text content parts. The check runs before any network call.
- **Drop and report** when ignoring a parameter only loses a nicety: `seed`, penalties, `logprobs`/`top_logprobs`, `response_format`, `logit_bias`, `parallel_tool_calls`, and any other unknown parameter. Every drop is listed in the `x-gateway-dropped-params` response header.
- **`temperature` and `top_p` are dropped and reported too,** not forwarded. Current Claude models (Opus, Sonnet and Haiku 5.5) reject non-default sampling values with a 400, and API version `2026-10-21` rejects them on every model. Clamping `temperature` to 0–1, which ADR-001 anticipated, would still fail there.

## Alternatives considered
- **Clamp `temperature` to 0–1 and forward `top_p`:** this was the first design, but it turns every sampling request to a current Claude model into an upstream 400.
- **Silently ignore everything unsupported:** most permissive, but callers cannot tell when, for example, JSON mode or a seed had no effect.
- **Reject everything unsupported:** strictest, but it breaks common clients that send defaults such as `seed` or `logprobs: false`.
- **Anthropic's OpenAI-compatibility endpoint:** less code, but it puts Anthropic's own drop/reject choices out of our control and hides Messages-only features we want later.

## Consequences
- OpenAI SDK users can call `claude-*` models unchanged. The header tells them what was not honoured.
- Sampling settings have no effect on Claude, even on older models that would accept them. A per-model allowlist could forward them there if anyone needs it.
- Tool calling, images and `n > 1` fail loudly until they are translated. Adding one moves it from the reject list into the translator, with tests.
- `response_format` is dropped, so JSON mode is not enforced on Claude. Map it to structured outputs later if callers need it.
