"""SWE-agent AbstractModel adapters delegating transport, retries, deadlines, and costs to common/llm.py."""
from __future__ import annotations

from copy import deepcopy
import json
import time
from typing import Any

import litellm

from agent_research.common.llm import (
    ChatTransport,
    DeadlineExceeded,
    RequestPolicy,
    api_messages,
    count_tokens,
    resolve_cost_tracking,
    resolve_sampling_config,
    resolve_thinking_config,
)
from agent_research.common.output import SMOKE_MODEL
from agent_research.common.smoke import (
    SMOKE_COMMANDS,
    SMOKE_SUMMARY,
    resolve_smoke_call,
    scripted_response,
    spreadsheet_smoke_calls,
)
from sweagent.agent.models import (
    GLOBAL_STATS,
    GLOBAL_STATS_LOCK,
    AbstractModel,
    GenericAPIModelConfig,
    InstanceStats,
    _extract_reasoning_fields,
)
from sweagent.tools.tools import ToolConfig

__all__ = [
    "ChatTransport",
    "DeadlineExceeded",
    "RequestPolicy",
    "ResearchSweModel",
    "SmokeSweModel",
    "resolve_cost_tracking",
    "resolve_sampling_config",
    "resolve_thinking_config",
]

_REASONING_FIELDS = ("reasoning_content", "thinking_blocks", "reasoning_items", "reasoning_details")


class ResearchSweModel(AbstractModel):
    """Credential-safe SWE-agent model backed by common.llm.ChatTransport."""

    def __init__(
        self,
        *,
        model_name: str,
        tools: ToolConfig,
        model_kwargs: dict[str, Any] | None = None,
        api_key: str | None = None,
        cost_tracking: str = "default",
        retry_config: dict[str, Any] | None = None,
        wall_time_limit: int = 0,
        max_output_tokens: int | None = None,
        max_input_tokens: int | None = None,
        sampling_config: dict[str, Any] | None = None,
    ):
        kwargs = dict(model_kwargs or {})
        kwargs.pop("api_key", None)
        sampling = sampling_config or resolve_sampling_config()
        # Keep api_key=None in the Pydantic config so it is never serialized.
        self.config = GenericAPIModelConfig(
            name=model_name,
            api_base=kwargs.get("api_base"),
            api_key=None,
            per_instance_cost_limit=0.0,
            total_cost_limit=0.0,
            per_instance_call_limit=0,
            temperature=sampling.get("temperature", 0.0),
            top_p=sampling.get("top_p", 1.0),
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
        )
        self.tools = tools
        self.tool_schemas = deepcopy(tools.tools)
        self.stats = InstanceStats()
        self.max_output_tokens = max_output_tokens
        self.max_input_tokens = max_input_tokens
        self.transport = ChatTransport(
            model_name=model_name,
            model_kwargs=kwargs,
            api_key=api_key,
            cost_tracking=cost_tracking,
            retry_config=retry_config,
            wall_time_limit=wall_time_limit,
            max_output_tokens=max_output_tokens,
        )
        self.last_response_record: dict[str, Any] | None = None

    def prepare_messages_for_api(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert SWE-agent or OpenAI-chat history items into clean API messages."""
        cleaned: list[dict[str, Any]] = []
        for item in history:
            role = item["role"]
            msg: dict[str, Any] = {"role": role, "content": deepcopy(item.get("content", ""))}
            if role == "tool":
                call_id = item.get("tool_call_id")
                if call_id is None and item.get("tool_call_ids"):
                    call_id = item["tool_call_ids"][0]
                if call_id is not None:
                    msg["tool_call_id"] = call_id
            elif role == "assistant":
                raw_calls = item.get("tool_calls")
                if raw_calls is not None:
                    if _has_invalid_tool_call_json(raw_calls):
                        msg["content"] = _append_omitted_tool_call_note(msg.get("content"))
                    else:
                        msg["tool_calls"] = deepcopy(raw_calls)
                for field in _REASONING_FIELDS:
                    if item.get(field) is not None:
                        msg[field] = deepcopy(item[field])
            if "cache_control" in item:
                msg["cache_control"] = deepcopy(item["cache_control"])
            cleaned.append(msg)
        return api_messages(cleaned)

    def count_tokens(self, history: list[dict[str, Any]]) -> int:
        return count_tokens(self.config.name, self.prepare_messages_for_api(history), self.tool_schemas)

    def _request(self, messages: list[dict[str, Any]], **kwargs: Any):
        summary = kwargs.pop("_summary", False)
        tools = None if summary else (self.tool_schemas if self.tools.use_function_calling else None)
        if self.max_output_tokens:
            kwargs.setdefault("max_tokens", self.max_output_tokens)
        try:
            return self.transport.request(messages, tools=tools, **kwargs)
        except litellm.BadRequestError as error:
            if "is longer than the model's context length" in str(error):
                raise litellm.ContextWindowExceededError(
                    message=str(error),
                    model=self.config.name,
                    llm_provider="",
                ) from error
            raise

    def summarize_request(self, prompt: str, max_tokens: int):
        """Send a tool-free context summary request and return (response, cost_info)."""
        response = self._request([{"role": "user", "content": prompt}], _summary=True, max_tokens=max_tokens)
        cost_info = self.transport.cost(response)
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or 0
        with GLOBAL_STATS_LOCK:
            GLOBAL_STATS.total_cost += cost_info["cost"]
        self.stats.instance_cost += cost_info["cost"]
        self.stats.tokens_sent += int(prompt_tokens)
        self.stats.tokens_received += int(completion_tokens)
        self.stats.api_calls += 1
        return response, cost_info

    def query(self, history: list[dict[str, Any]], action_prompt: str = "> ", **kwargs: Any) -> dict[str, Any]:
        del action_prompt
        prepared = self.prepare_messages_for_api(history)
        response = self._request(prepared, **kwargs)
        cost_info = self.transport.cost(response)
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or 0
        with GLOBAL_STATS_LOCK:
            GLOBAL_STATS.total_cost += cost_info["cost"]
        self.stats.instance_cost += cost_info["cost"]
        self.stats.tokens_sent += int(prompt_tokens)
        self.stats.tokens_received += int(completion_tokens)
        self.stats.api_calls += 1

        msg_obj = response.choices[0].message
        content = msg_obj.content or ""
        output_dict: dict[str, Any] = {"message": content}
        if self.tools.use_function_calling:
            raw_calls = getattr(msg_obj, "tool_calls", None)
            output_dict["tool_calls"] = (
                [call.to_dict() if hasattr(call, "to_dict") else call.model_dump() for call in raw_calls]
                if raw_calls
                else []
            )
        output_dict.update(_extract_reasoning_fields(msg_obj))

        chat_msg = msg_obj.model_dump()
        chat_msg["extra"] = {
            "response": response.model_dump(),
            "cost": cost_info["cost"],
            "cost_available": cost_info["cost_available"],
            "timestamp": time.time(),
        }
        self.last_response_record = {
            "chat_message": chat_msg,
            "output": output_dict,
            "cost_info": cost_info,
        }
        return output_dict

    def serialize(self) -> dict[str, Any]:
        data = self.transport.serialize()
        model_kwargs = dict(data.get("model_kwargs") or {})
        model_kwargs.pop("api_key", None)
        return {
            "model_name": data["model_name"],
            "model_kwargs": model_kwargs,
            "cost_tracking": data["cost_tracking"],
            "retry": data["retry"],
            "request_attempts": data["request_attempts"],
            "request_events": data["request_events"],
        }


class SmokeSweModel(ResearchSweModel):
    """Deterministic engineering smoke model with SWE-agent bash/spreadsheet tool calls."""

    def __init__(
        self,
        *,
        tools: ToolConfig | None = None,
        commands: tuple[str, ...] | list[str] | None = None,
        task_context: dict[str, Any] | None = None,
        ssb_tools: bool = False,
        model_name: str = SMOKE_MODEL,
        **kwargs: Any,
    ):
        kwargs.pop("cost_tracking", None)
        kwargs.pop("api_key", None)
        super().__init__(
            model_name=model_name,
            tools=tools or ToolConfig(),
            cost_tracking="ignore_errors",
            api_key=None,
            **kwargs,
        )
        self.ssb_tools = ssb_tools
        self.task_context = dict(task_context or {})
        if "spreadsheet_path" in self.task_context:
            self._calls = spreadsheet_smoke_calls(
                self.task_context, "spreadsheet" if ssb_tools else "bash_only"
            )
            self._prefix = "ssb-smoke-"
            self._thought = "Engineering smoke tool check."
        else:
            cmds = SMOKE_COMMANDS if commands is None else commands
            self._calls = iter(("bash", {"command": command}) for command in cmds)
            self._prefix = "smoke-"
            self._thought = "Deterministic engineering smoke test."
        self._sequence = 0

    def _request(self, messages: list[dict[str, Any]], **kwargs: Any):
        if kwargs.get("_summary"):
            return scripted_response(self.config.name, content=SMOKE_SUMMARY, summary=True)
        name, args = next(self._calls)
        self._sequence += 1
        resolved_args = resolve_smoke_call(name, args, messages)
        return scripted_response(
            self.config.name,
            call=(name, resolved_args),
            call_id=f"{self._prefix}{self._sequence}",
            content=self._thought,
        )


def _has_invalid_tool_call_json(tool_calls: Any) -> bool:
    if not isinstance(tool_calls, list):
        return True
    for call in tool_calls:
        if not isinstance(call, dict):
            return True
        fn = call.get("function")
        if not isinstance(fn, dict):
            return True
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except (ValueError, TypeError):
                return True
            if not isinstance(parsed, dict):
                return True
        elif not isinstance(args, dict):
            return True
    return False


def _append_omitted_tool_call_note(content: Any) -> Any:
    note = "[Invalid JSON tool call omitted]"
    if content is None or content == "":
        return note
    if isinstance(content, str):
        return f"{content}\n{note}"
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return note
