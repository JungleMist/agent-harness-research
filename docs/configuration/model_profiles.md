# Model profile adjustments

Local Qwen profiles explicitly use the non-secret placeholder `api_key: "local"`, so loopback services do not inherit a remote credential from OPENAI_API_KEY. This string is a local-service placeholder, not a real API credential.

Only local_qwen35-9b.yaml changes request retries from 20 to 2 total attempts, including the first; other profiles retain their retry policies. remote.yaml now declares max_input_tokens=32000 and max_output_tokens=4000. The output cap is sent on actual model requests; the input value is a declared context-processing budget, not a probe of provider capacity. Account for these profile changes when comparing new and historical runs.
