"""Neutral model transport: profile resolution, credential-safe retries and costs.

No harness imports. LiteLLM's cost-map cache must stay local before litellm is imported.
"""
import ipaddress
import logging
import math
import os
import time
from copy import deepcopy
from urllib.parse import urlsplit

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

REQUEST_DEFAULTS = {"retries": 20, "min_wait": 10.0, "max_wait": 120.0}
SAMPLING_DEFAULTS = {"temperature": 0, "top_p": 1}
MODEL_FIELDS = {"seed", "name", "base_url", "api_key", "cost_tracking", "request_timeout", "retry",
                "max_input_tokens", "max_output_tokens", "temperature", "top_p", "top_k",
                "thinking", "enable_thinking", "thinking_token_budget", "thinking_style", "resolved"}
# Request parameter that switches reasoning: vLLM chat-template kwargs, or DeepSeek's thinking object.
THINKING_STYLES = ("chat_template_kwargs", "deepseek")
API_ONLY_KEYS = {"extra", "message_type", "tags", "is_demo"}


def load_project_env(root, loader) -> None:
    """Batch children use their initial snapshot and never reload project .env."""
    if os.environ.get("AGENT_RESEARCH_BATCH_SNAPSHOT") != "1":
        loader(root / ".env", override=False)


def resolve_model_config(settings, model_name=None) -> dict:
    settings = settings or {}
    if not isinstance(settings, dict) or set(settings) - MODEL_FIELDS:
        raise ValueError("model accepts name/base_url/api_key/cost_tracking/request_timeout/retry/max_input_tokens/max_output_tokens/temperature/top_p/top_k/thinking/enable_thinking/thinking_style")
    resolved_snapshot = settings.get("resolved", False)
    if type(resolved_snapshot) is not bool:
        raise ValueError("model.resolved must be a boolean")

    def value(field, fallback):
        raw = settings.get(field)
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"model.{field} must be a string or null")
        raw = raw.strip() if raw else ""
        if raw.startswith("${") and raw.endswith("}"):
            name = raw[2:-1]
            if resolved_snapshot and name not in os.environ:
                raise ValueError(f"Snapshot credential environment variable is unavailable: {name}")
            raw = os.environ.get(name, "")
        return raw or (None if resolved_snapshot else os.environ.get(fallback)) or None

    resolved = {"name": model_name or value("name", "AGENT_MODEL"),
                "base_url": value("base_url", "OPENAI_BASE_URL"),
                "api_key": value("api_key", "OPENAI_API_KEY")}
    if not resolved["name"]:
        raise ValueError("Set model.name in the model config, --model, or AGENT_MODEL")
    if {"enable_thinking", "thinking_token_budget", "thinking_style"} & set(settings):
        resolve_thinking_config(settings)
    thinking = settings.get("thinking")
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError("model.thinking must be a boolean or null")
    return resolved


def resolve_sampling_config(settings=None) -> dict:
    """Explicit defaults for every harness; keep zero instead of treating it as missing."""
    settings = settings or {}
    result = {field: settings.get(field, default) for field, default in SAMPLING_DEFAULTS.items()}
    for field, value in result.items():
        upper = 2 if field == "temperature" else 1
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= upper):
            raise ValueError(f"model.{field} must be a finite number between 0 and {upper}")
    # Optional: omitting top_k keeps the endpoint default. vLLM treats 0 and -1 as disabled.
    if "top_k" in settings:
        top_k = settings["top_k"]
        if type(top_k) is not int or top_k < -1:
            raise ValueError("model.top_k must be an integer >= -1 (0 or -1 disables top-k filtering)")
        result["top_k"] = top_k
    if "seed" in settings:
        if type(settings["seed"]) is not int:
            raise ValueError("model.seed must be an integer")
        result["seed"] = settings["seed"]
    return result


def resolve_thinking_config(settings=None) -> dict:
    """Translate model.thinking into request kwargs for reasoning-mode control.

    ``True`` (default; null counts as unset) keeps the current behavior and sends
    nothing: the endpoint's chat-template default applies. ``False`` explicitly
    disables reasoning for OpenAI-compatible endpoints (vLLM
    ``chat_template_kwargs.enable_thinking``).

    ``model.thinking_style`` selects the request parameter. The default
    ``chat_template_kwargs`` is the vLLM convention above. ``deepseek`` sends the
    endpoint's native ``thinking: {"type": "enabled" | "disabled"}`` object instead,
    which is the only switch that endpoint honors; it has no native
    ``thinking_token_budget``, so reasoning limits use the total output cap.
    """
    settings = settings or {}
    style = settings.get("thinking_style", "chat_template_kwargs")
    if style not in THINKING_STYLES:
        raise ValueError(f"model.thinking_style must be one of {', '.join(THINKING_STYLES)}")
    deepseek = style == "deepseek"
    if "thinking_token_budget" in settings:
        budget = settings["thinking_token_budget"]
        if type(budget) is not int or budget < 1 or settings.get("enable_thinking") is not True:
            raise ValueError("thinking_token_budget requires explicit enable_thinking=true and a positive integer")
        if deepseek:
            raise ValueError("model.thinking_style deepseek has no native thinking_token_budget; use a total output cap")
    if "enable_thinking" in settings:
        value = settings["enable_thinking"]
        if type(value) is not bool or settings.get("thinking") is not None:
            raise ValueError("Use a boolean model.enable_thinking without model.thinking")
        if deepseek:
            return {"extra_body": {"thinking": {"type": "enabled" if value else "disabled"}}}
        body = {"chat_template_kwargs": {"enable_thinking": value}}
        if "thinking_token_budget" in settings:
            body["thinking_token_budget"] = settings["thinking_token_budget"]
        return {"extra_body": body}
    thinking = settings.get("thinking", True)
    if thinking is False:
        off = {"thinking": {"type": "disabled"}} if deepseek else {"chat_template_kwargs": {"enable_thinking": False}}
        return {"extra_body": off}
    if thinking is not True and thinking is not None:
        raise ValueError("model.thinking must be a boolean or null")
    return {}


def resolve_cost_tracking(settings, base_url) -> str:
    settings = settings or {}
    policy = settings.get("cost_tracking") or os.environ.get("MSWEA_COST_TRACKING") or "auto"
    if policy not in {"auto", "default", "ignore_errors"}:
        raise ValueError("model.cost_tracking must be auto, default or ignore_errors")
    if policy != "auto":
        return policy
    host = urlsplit(base_url or "").hostname or ""
    local = host.lower() in {"localhost", "host.docker.internal"}
    try:
        address = ipaddress.ip_address(host)
        local = local or address.is_loopback or address.is_private
    except ValueError:
        pass
    return "ignore_errors" if local else "default"


def resolve_request_config(settings) -> dict:
    settings = settings or {}
    timeout = settings.get("request_timeout", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("model.request_timeout must be a positive finite number")
    retry = settings.get("retry") or {}
    if not isinstance(retry, dict) or set(retry) - set(REQUEST_DEFAULTS):
        raise ValueError("model.retry accepts retries, min_wait and max_wait")
    retry = REQUEST_DEFAULTS | retry
    if type(retry["retries"]) is not int or retry["retries"] < 1:
        raise ValueError("model.retry.retries must be a positive integer (total attempts)")
    for field in ("min_wait", "max_wait"):
        value = retry[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Retry waits must be nonnegative finite numbers")
    if retry["max_wait"] < retry["min_wait"]:
        raise ValueError("retry.max_wait must be >= min_wait")
    return {"request_timeout": timeout, "retry": retry}


class DeadlineExceeded(RuntimeError):
    """The task wall-time budget ended during a model request or retry wait."""


class RequestPolicy:
    """Our request loop owns retries, clamped to the remaining task wall time.

    ``per_request_limit`` optionally caps one ``call`` (including its retries and waits),
    independently of the session-level wall-time deadline. Harnesses whose client has its
    own shorter request timeout (CodeBuddy CLI's OpenAI client defaults to 600s) use it to
    stop cleanly before the client abandons the request.
    """

    def __init__(self, retry_config=None, wall_time_limit=0, per_request_limit=None):
        if per_request_limit is not None and (
                isinstance(per_request_limit, bool) or not isinstance(per_request_limit, (int, float))
                or not math.isfinite(per_request_limit) or per_request_limit <= 0):
            raise ValueError("per_request_limit must be a positive finite number or null")
        self.retry_config = retry_config or dict(REQUEST_DEFAULTS)
        self.deadline = time.monotonic() + wall_time_limit if wall_time_limit > 0 else None
        self.per_request_limit = per_request_limit
        self.attempts = 0
        self.events = []

    def remaining(self, request_deadline=None):
        deadline = self.deadline
        per_request = (request_deadline is not None
                       and (deadline is None or request_deadline < deadline))
        if per_request:
            deadline = request_deadline
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise DeadlineExceeded("Model request exceeded its per-request time limit" if per_request
                                   else "TimeExceeded during model request/retry")
        return remaining

    def call(self, send, timeout):
        """Call send(timeout) with transient-error retries; permanent errors raise at once."""
        import litellm
        from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_random_exponential
        config = self.retry_config
        backoff = wait_random_exponential(min=config["min_wait"], max=config["max_wait"])
        request_deadline = time.monotonic() + self.per_request_limit if self.per_request_limit else None

        def wait(state):
            delay = backoff(state)
            remaining = self.remaining(request_deadline)
            return delay if remaining is None else min(delay, remaining)

        def report(state):
            logging.getLogger(__name__).warning(
                "Retrying LM request: attempt %s/%s failed (%s)", state.attempt_number,
                config["retries"], type(state.outcome.exception()).__name__)
        try:
            for attempt in Retrying(stop=stop_after_attempt(config["retries"]), wait=wait,
                    retry=retry_if_exception_type((litellm.Timeout, litellm.APIConnectionError,
                                                  litellm.RateLimitError, litellm.InternalServerError)),
                    before_sleep=report, reraise=True):
                with attempt:
                    remaining = self.remaining(request_deadline)
                    self.attempts += 1
                    started = time.monotonic()
                    try:
                        response = send(min(timeout, remaining) if remaining is not None else timeout)
                    except Exception as error:
                        self.events.append({"attempt": self.attempts, "seconds": time.monotonic() - started, "status": type(error).__name__})
                        raise
                    else:
                        self.events.append({"attempt": self.attempts, "seconds": time.monotonic() - started, "status": "success"})
            return response
        except Exception:
            self.remaining(request_deadline)
            raise


def api_messages(messages):
    """Model-facing copy: drop bookkeeping keys; thinking blocks precede other blocks."""
    result = []
    for message in messages:
        item = {key: value for key, value in message.items() if key not in API_ONLY_KEYS}
        content = item.get("content")
        if item.get("role") == "assistant" and isinstance(content, list):
            is_thinking = [isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking") for b in content]
            thinking = [b for b, flag in zip(content, is_thinking) if flag]
            if thinking:
                other = [b for b, flag in zip(content, is_thinking) if not flag]
                item["content"] = thinking + (other or [{"type": "text", "text": ""}])
        result.append(item)
    return result


def count_tokens(model_name, messages, tools):
    """Input-token estimate of an API message list plus the declared tool schemas."""
    import json
    import litellm
    messages = deepcopy(messages)
    for item in messages:
        for key in ("cache_control", "thinking_blocks", "reasoning_items", "reasoning_details"):
            item.pop(key, None)
    messages.append({"role": "user", "content": json.dumps(tools, ensure_ascii=False)})
    return litellm.token_counter(model=model_name, messages=messages)


class ChatTransport:
    """LiteLLM chat completions without serializing credentials."""

    def __init__(self, *, model_name, model_kwargs=None, api_key=None, cost_tracking="default",
                 retry_config=None, wall_time_limit=0, max_output_tokens=None, per_request_limit=None):
        self.model_name = model_name
        self.model_kwargs = dict(model_kwargs or {})
        self._api_key = api_key
        self.cost_tracking = cost_tracking
        self.max_output_tokens = max_output_tokens
        self.policy = RequestPolicy(retry_config, wall_time_limit, per_request_limit)

    def _send(self, messages, options):
        import litellm
        return litellm.completion(model=self.model_name, messages=messages, **options)

    def request(self, messages, *, tools=None, **kwargs):
        """tools=None is a tool-free auxiliary request (for example a context summary)."""
        def send(timeout):
            options = self.model_kwargs | kwargs | {"timeout": timeout}
            if self._api_key:
                options["api_key"] = self._api_key
            # The declared cap applies on every provider; explicit kwargs (summary caps) win.
            if self.max_output_tokens:
                options.setdefault("max_tokens", self.max_output_tokens)
            if tools is None:
                options.pop("tools", None)
                options.pop("tool_choice", None)
            else:
                options["tools"] = deepcopy(tools)
            return self._send(messages, options)
        return self.policy.call(send, self.model_kwargs.get("timeout", 300))

    def cost(self, response) -> dict:
        """Zero is the unknown-price placeholder; strict tracking raises instead."""
        import litellm
        try:
            cost = litellm.cost_calculator.completion_cost(response, model=self.model_name)
            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")
        except Exception as error:
            if self.cost_tracking != "ignore_errors":
                raise RuntimeError(f"Error calculating cost for model {self.model_name}: {error}; "
                                   "set model.cost_tracking: ignore_errors for unpriced models") from error
            cost = 0.0
        return {"cost": cost, "cost_available": cost > 0}

    def serialize(self) -> dict:
        return {"model_name": self.model_name, "model_kwargs": deepcopy(self.model_kwargs),
                "cost_tracking": self.cost_tracking, "retry": dict(self.policy.retry_config),
                "request_attempts": self.policy.attempts, "request_events": list(self.policy.events)}
