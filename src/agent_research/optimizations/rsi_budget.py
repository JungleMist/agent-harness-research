"""Per-request RSI reasoning limits; native limits require an advertised vLLM capability."""
import httpx


def normalize_budget(settings, *, observer):
    defaults = {"mode": "vllm", "thinking_tokens": 2048}
    defaults.update({"observation_answer_tokens": 512, "synthesis_answer_tokens": 2048}
                    if observer else {"answer_tokens": 2048})
    if not isinstance(settings, dict) or settings.keys() - defaults.keys():
        raise ValueError("Unknown RSI reasoning_budget fields")
    budget = defaults | settings
    if budget["mode"] not in ("vllm", "total_only") or any(
            type(value) is not int or value < 1 for key, value in budget.items() if key != "mode"):
        raise ValueError("Invalid RSI reasoning_budget")
    return budget


def request_budget(budget, thinking, stage):
    answer_key = "answer_tokens" if stage == "coach" else stage + "_answer_tokens"
    thought = budget["thinking_tokens"] if thinking else 0
    fields = {"enable_thinking": thinking}
    if thought and budget["mode"] == "vllm":
        fields["thinking_token_budget"] = thought
    return fields, thought + budget[answer_key]


def check_budget_capability(config, model):
    """Inspect the serving schema before dispatching any subject tasks. No generation."""
    native = any(config.get(role, {}).get("thinking") and
                 config[role].get("reasoning_budget", {}).get("mode") == "vllm"
                 for role in (("observer", "coach") if config["strategy"] == "l1_l2" else ("observer",)))
    if not native:
        return
    base = (model.get("base_url") or "").rstrip("/").removesuffix("/v1")
    if not base:
        raise ValueError("Native RSI thinking budgets require an explicit vLLM base_url")
    headers = {"Authorization": "Bearer " + model["api_key"]} if model.get("api_key") else {}
    try:
        response = httpx.get(base + "/openapi.json", headers=headers, timeout=10)
        response.raise_for_status()
        spec = response.json()
        schemas = spec["components"]["schemas"]
        routes = [route for path, route in spec["paths"].items() if path.endswith("/chat/completions")]
        request = routes[0]["post"]["requestBody"]["content"]["application/json"]["schema"]
        if "$ref" in request:
            request = schemas[request["$ref"].rsplit("/", 1)[1]]
        supported = "thinking_token_budget" in request["properties"]
    except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError) as error:
        raise ValueError("Cannot verify chat completion thinking_token_budget in endpoint OpenAPI schema") from error
    if not supported:
        raise ValueError("Endpoint does not advertise thinking_token_budget; total_only is an explicit alternative")
