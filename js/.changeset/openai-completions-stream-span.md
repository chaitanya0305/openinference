---
"@arizeai/openinference-instrumentation-openai": patch
---

End the span of a streamed `completions.create({ stream: true })` request. The span was never ended, so the call was missing from the trace; it now ends when the stream does and records the streamed text, finish reason, response model and token usage.
