# Model profile adjustments

Local Qwen profiles explicitly use the non-secret placeholder `api_key: "local"`, so loopback services do not inherit a remote credential from OPENAI_API_KEY. This string is a local-service placeholder, not a real API credential.

Only local_qwen35-9b.yaml changes request retries from 20 to 2 total attempts, including the first; other profiles retain their retry policies. remote.yaml now declares max_input_tokens=32000 and max_output_tokens=4000. The output cap is sent on actual model requests; the input value is a declared context-processing budget, not a probe of provider capacity. Account for these profile changes when comparing new and historical runs.

**2026-12-07 context policy:** `context_management` is a required base-harness component for every real-model run, and any API context-limit / context-window overflow error is outside the research scope and must never occur. Because `max_input_tokens` does not probe endpoint capacity, set `max_input_tokens + max_output_tokens` (leaving tokenizer headroom) within the endpoint's actual served context window (e.g., vLLM `--max-model-len`) and always pair real-model runs with an agent profile that enables `context_management`.
