"""LLM configuration, validated at method initialization, and the injected client protocol.

RSI owns what is requested (model identity, sampling, reasoning mode and budgets, output caps).
The caller injects how it is sent: a ``ClientFactory`` returning a ``ChatClient``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Protocol

from rsi.store import digest


def check_sampling(temperature, top_p):
    for name, value, upper in (("temperature", temperature, 2), ("top_p", top_p, 1)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= upper):
            raise ValueError(f"{name} must be a finite number between 0 and {upper}")


def _optional_positive(name, value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"{name} must be a positive integer or null")


@dataclass(frozen=True)
class LLMConfig:
    """Resolved model identity and defaults. The key is never serialized by RSI."""
    model: str
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    temperature: float = 0
    top_p: float = 1
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("LLMConfig.model must be a nonempty string")
        for name in ("base_url", "api_key"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"LLMConfig.{name} must be a nonempty string or null")
        check_sampling(self.temperature, self.top_p)
        _optional_positive("max_input_tokens", self.max_input_tokens)
        _optional_positive("max_output_tokens", self.max_output_tokens)

    def identity(self):
        return {"model": self.model, "endpoint_sha256": digest(self.base_url)}

    def verify_reasoning_budget(self, *, timeout=10):
        """Inspect the serving OpenAPI schema for vLLM ``thinking_token_budget``. No generation."""
        import httpx

        base = (self.base_url or "").rstrip("/").removesuffix("/v1")
        if not base:
            raise ValueError("Native RSI thinking budgets require an explicit vLLM base_url")
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        try:
            response = httpx.get(base + "/openapi.json", headers=headers, timeout=timeout)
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


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float

    def __post_init__(self):
        check_sampling(self.temperature, self.top_p)

    def to_dict(self):
        return {"temperature": self.temperature, "top_p": self.top_p}


@dataclass(frozen=True)
class Completion:
    content: str | None
    finish_reason: str | None
    usage: dict | None = None

    @property
    def reasoning_tokens(self):
        return ((self.usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")


class ChatClient(Protocol):
    """One tool-free JSON-schema chat request per ``complete`` call.

    ``thinking=None`` sends no reasoning parameter (endpoint default); a boolean is sent
    explicitly. ``thinking_token_budget`` is only passed together with ``thinking=True``.
    Transport retries belong to the client; RSI handles response-format retries.
    """

    def complete(self, messages: list[dict], *, max_tokens: int, response_format: dict,
                 thinking: bool | None = None, thinking_token_budget: int | None = None) -> Completion: ...

    def count_tokens(self, messages: list[dict]) -> int: ...

    def describe(self) -> dict: ...


# (config, sampling, wall_seconds) -> client whose requests share that wall-time allowance.
ClientFactory = Callable[[LLMConfig, Sampling, float], ChatClient]


def normalize_budget(settings, *, observer):
    """Per-request reasoning limits; native limits need an advertised vLLM capability."""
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
    """Return (thinking, thinking_token_budget or None, total output cap) for one request."""
    answer_key = "answer_tokens" if stage == "coach" else stage + "_answer_tokens"
    thought = budget["thinking_tokens"] if thinking else 0
    native = thought if thought and budget["mode"] == "vllm" else None
    return thinking, native, thought + budget[answer_key]
