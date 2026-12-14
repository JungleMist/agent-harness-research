"""RSI LLM configuration from project profiles and the injected chat client implementations."""
import json

from rsi import Completion, LLMConfig

from agent_research.common.llm import ChatTransport, count_tokens, resolve_sampling_config, resolve_thinking_config

SMOKE_MODEL = "engineering_smoke"


def llm_config(adapter, *, smoke):
    """Resolve the subject's model profile once; RSI validates it at method initialization."""
    model = adapter.config["model"]
    sampling = resolve_sampling_config(model)
    limits = {"max_input_tokens": model.get("max_input_tokens"), "max_output_tokens": model.get("max_output_tokens")}
    if smoke:
        return LLMConfig(model=SMOKE_MODEL, **sampling, **limits)
    resolved = adapter.resolve_model_config()
    return LLMConfig(model=resolved["name"], base_url=resolved["base_url"], api_key=resolved["api_key"],
                     **sampling, **limits)


class TransportClient:
    """rsi.ChatClient over the project's credential-safe ChatTransport.

    ``thinking_style`` is the profile's reasoning-switch parameter, so an explicit
    ``thinking=False`` (judges, the length fallback) reaches endpoints that ignore vLLM
    chat-template kwargs.
    """

    def __init__(self, transport, model, thinking_style="chat_template_kwargs"):
        self.transport, self.model, self.thinking_style = transport, model, thinking_style

    def complete(self, messages, *, max_tokens, response_format, thinking=None, thinking_token_budget=None):
        fields = {}
        if thinking is not None:
            settings = {"enable_thinking": thinking, "thinking_style": self.thinking_style}
            if thinking_token_budget is not None:
                settings["thinking_token_budget"] = thinking_token_budget
            fields = resolve_thinking_config(settings)
        response = self.transport.request(messages, tools=None, max_tokens=max_tokens,
                                          response_format=response_format, **fields)
        choice = response.choices[0] if response.choices else None
        return Completion(choice.message.content if choice else None, getattr(choice, "finish_reason", None),
                          response.usage.model_dump() if response.usage else None)

    def count_tokens(self, messages):
        return count_tokens(self.model, messages, None)

    def describe(self):
        return self.transport.serialize()


def client_factory(adapter):
    """Each RSI session gets its own transport and wall-time allowance; retries follow the profile."""
    request = adapter.resolve_request_config()
    style = adapter.config["model"].get("thinking_style", "chat_template_kwargs")

    def connect(llm, sampling, wall_seconds):
        transport = ChatTransport(
            model_name=llm.model, api_key=llm.api_key, retry_config=request["retry"], wall_time_limit=wall_seconds,
            model_kwargs={"api_base": llm.base_url, "timeout": request["request_timeout"], "num_retries": 0,
                          **sampling.to_dict()})
        return TransportClient(transport, llm.model, style)
    return connect


class ScriptedClient:
    """Engineering smoke: schema-valid canned answers that cite the first allowed evidence ID."""

    def complete(self, messages, *, max_tokens, response_format, thinking=None, thinking_token_budget=None):
        properties = response_format["json_schema"]["schema"]["properties"]
        if "observation" in properties:
            value = {"observation": "scripted observation"}
        elif "lessons" in properties:
            refs = properties["lessons"]["items"]["properties"]["evidence_ids"]["items"]["enum"]
            value = {"lessons": [{"condition": "editing a workbook", "action": "check the target sheet before writing",
                                  "category": None, "evidence_ids": refs[:1]}]}
        else:
            value = {"candidate_id": properties["candidate_id"]["enum"][0], "reason": "scripted selection"}
            if "evidence_ids" in properties:
                value["evidence_ids"] = properties["evidence_ids"]["items"]["enum"][:1]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return Completion(json.dumps(value), "stop", usage)

    def count_tokens(self, messages):
        return len(json.dumps(messages)) // 4

    def describe(self):
        return {"scripted": True, "engineering_smoke": True}


def scripted_factory(llm, sampling, wall_seconds):
    return ScriptedClient()
