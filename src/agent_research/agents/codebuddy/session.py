"""Host-side request preparation, accounting, and native CodeBuddy batch admission."""
from copy import deepcopy
import json
import logging
import re
import shlex
import time
from uuid import uuid4

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common import llm
from agent_research.common.config import extension_options
from agent_research.common.smoke import (
    SMOKE_COMMANDS, SMOKE_SUMMARY, bash_smoke_commands, resolve_smoke_call,
    scripted_response, spreadsheet_smoke_calls,
)
from agent_research.optimizations.context_management import (
    ContextManagementConfig, ContextPipeline, ContextWindowExceededError, input_limit, summary_usage_entry,
)
from agent_research.optimizations.gepa_context.injection import GepaContextRuntime
from agent_research.optimizations.skillopt_context.injection import SkillOptContextRuntime
from agent_research.prompts.spreadsheetbench import task_context
from agent_research.tools.spreadsheet import SSB_TOOLS
from .events import BatchLedger, PARALLEL_POLICY

# CodeBuddy CLI 2.109.3's OpenAI client defaults to a 600s HTTP timeout and exits when it
# fires. Stop one model request (including retries) cleanly before the CLI can abandon it.
MODEL_REQUEST_LIMIT_SECONDS = 540


def _append_content(message: dict, suffix: str) -> None:
    content = message.get("content")
    if isinstance(content, list):
        message["content"] = [*content, {"type": "text", "text": suffix}]
    elif isinstance(content, str):
        message["content"] = content + suffix
    elif content is None:
        message["content"] = suffix


def _validate_tool_args(schema_params: dict, raw_args) -> tuple[dict | None, str | None]:
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (ValueError, TypeError):
        return None, "Error: Tool call arguments are not valid JSON."
    if not isinstance(args, dict):
        return None, "Error: Tool call arguments must be a JSON object."
    props = schema_params.get("properties", {})
    required = schema_params.get("required", ())
    if set(args) - set(props) or set(required) - set(args):
        return None, "Error: Invalid or unexpected arguments; use only declared arguments."
    for key, value in args.items():
        kind = props[key].get("type")
        if (kind == "string" and not isinstance(value, str)) or (kind == "integer" and type(value) is not int):
            return None, f"Error: Invalid argument {key!r}; expected {kind}."
    return args, None


def _bash_error(name: str, message: str) -> dict:
    cmd = f"printf '%s\\n' {shlex.quote(message)} >&2; exit 2"
    return {"name": "Bash", "arguments": json.dumps({"command": cmd, "description": f"invalid {name}"})}


class Session:
    def __init__(self, adapter, task, model, smoke, steps):
        self.config = adapter.config
        self.model = model["name"]
        self.smoke = smoke
        self.steps = steps
        self.started = time.monotonic()
        self.calls = 0
        self.cost = 0.0
        self.known_cost = True
        self.ledger = BatchLedger()
        self.messages = []
        self.summaries = []
        self.requests = []
        self.tools = []
        self.result = None
        self.status = None
        self.admitted = []
        self.ssb = extension_options(self.config, "ssb-tools") is not None
        self.translated = {}
        self.format_errors = set()
        self.smoke_calls = None
        if smoke:
            try:
                workbook = task_context(task) if self.ssb else None
            except ValueError:
                workbook = None  # Generic CodeBuddy tasks need no workbook.
            if workbook:
                self.smoke_calls = spreadsheet_smoke_calls(workbook, "spreadsheet")
            else:
                self.smoke_calls = (("Bash", {"command": cmd, "description": "Smoke check"})
                                    for cmd in (bash_smoke_commands(task) or SMOKE_COMMANDS[:2]))
        self.prompts = dict(self.config.get("prompts") or self.config["agent"])
        self.gepa = self.skill = None
        if (opt := extension_options(self.config, "gepa_context")) is not None:
            self.gepa = GepaContextRuntime(opt)
            self.prompts = self.gepa.templates(self.prompts)
        if (opt := extension_options(self.config, "skillopt_context")) is not None:
            self.skill = SkillOptContextRuntime(opt)
            self.prompts = self.skill.templates(self.prompts)
        ctx_opt = extension_options(self.config, "context_management")
        if ctx_opt is None:
            raise ValueError("CodeBuddy requires the context_management extension")
        opts = ContextManagementConfig.model_validate(ctx_opt)
        self.input = input_limit(self.config["model"])
        self.output = self.config["model"]["max_output_tokens"]
        policy = adapter.resolve_request_config()
        kwargs = dict(num_retries=0, timeout=policy["request_timeout"], **llm.resolve_sampling_config(self.config["model"]),
                      **llm.resolve_thinking_config(self.config["model"]))
        if model["base_url"]:
            kwargs["api_base"] = model["base_url"]
        self.transport = llm.ChatTransport(model_name=self.model, model_kwargs=kwargs, api_key=model["api_key"],
            retry_config=policy["retry"], cost_tracking=adapter.resolve_cost_tracking(model["base_url"]),
            wall_time_limit=self.config["agent"].get("wall_time_limit_seconds", 0), max_output_tokens=self.output,
            per_request_limit=MODEL_REQUEST_LIMIT_SECONDS)
        self.pipeline = ContextPipeline(last_n=opts.last_n_observations, compaction=opts.context_compaction,
            max_input_tokens=self.input, count_tokens=self.count, summarize=self.summarize,
            logger=logging.getLogger(__name__), observation_truncation=opts.observation_truncation,
            summary_instruction=self.prompts.get("summary_instruction"))

    def count(self, messages):
        if self.smoke:
            # Deterministic offline estimate for synthetic requests only.
            return len(json.dumps(llm.api_messages(messages), ensure_ascii=False) + json.dumps(self.tools)) // 3 + 1
        return llm.count_tokens(self.model, llm.api_messages(messages), self.tools)

    def reserve(self):
        opts = self.config["agent"]
        if self.steps and self.calls >= self.steps or 0 < opts.get("cost_limit", 0) <= self.cost:
            raise StopDecision(ExitStatus.LIMITS_EXCEEDED, reason="model budget")
        if 0 < opts.get("wall_time_limit_seconds", 0) <= time.monotonic() - self.started:
            raise StopDecision(ExitStatus.TIME_EXCEEDED, reason="wall time")
        self.calls += 1

    def charge(self, response):
        cost = {"cost": 0, "cost_available": False} if self.smoke else self.transport.cost(response)
        self.cost += cost["cost"]
        self.known_cost &= cost["cost_available"]
        return cost

    def summarize(self, prompt, cap):
        if self.count([{"role": "user", "content": prompt}]) > self.input:
            raise ContextWindowExceededError("CodeBuddy summary exceeds the declared input budget")
        self.reserve()
        messages = [{"role": "user", "content": prompt}]
        response = (scripted_response(self.model, summary=True, content=SMOKE_SUMMARY) if self.smoke else
                    self.transport.request(messages, max_tokens=min(cap, self.output)))
        content, entry = summary_usage_entry(self.model, prompt, response, self.charge(response))
        self.summaries.append(entry)
        return content

    def settle(self, outcomes):
        self.ledger.settle(outcomes)
        if any(key not in self.format_errors and self.translated.get(key, {}).get("function", {}).get("name") == "submit"
               and self.ledger.returns.get(key) == 0 for key in self.admitted):
            self.status = "Submitted"
        if self.ledger.stop:
            self.status = "TimeExceeded"

    def request(self, frame):
        try:
            self.settle(frame["outcomes"])
        except ValueError as error:
            req = frame["request"]
            existing_ids = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
            self.messages.extend(
                deepcopy(m) for m in req["messages"]
                if m.get("role") == "tool" and m.get("tool_call_id") not in existing_ids
            )
            raise ValueError(f"{error}; roles={[m['role'] for m in req['messages']]}, "
                             f"tools={len(req.get('tools', []))}, outcomes={list(frame['outcomes'])}") from error
        if self.status:
            return {"stop": True}
        req = frame["request"]
        if req["model"] != "trial":
            raise ValueError("Unexpected CodeBuddy model route")
        raw = deepcopy(req["messages"])
        for message in raw:
            message.pop("agent", None)
            if message.get("tool_calls"):
                message["tool_calls"] = [self.translated.get(c["id"], c) for c in message["tool_calls"]]
            if message["role"] == "tool" and self.gepa:
                key = message["tool_call_id"]
                rc = self.ledger.returns.get(key)
                message["extra"] = {"returncode": rc}
                if key in self.format_errors:
                    _append_content(message, "\n" + self.gepa.config.slots["format_recovery"])
                elif rc not in (None, 0) or key in self.ledger.timeouts or (
                    frame["outcomes"].get(key, {}).get("hook_event_name") == "PostToolUseFailure"
                ):
                    _append_content(message, "\n" + self.gepa.config.slots["tool_error_recovery"])
        if not self.messages:
            self.messages.extend(deepcopy(raw))
        raw_tools = req["tools"] + (SSB_TOOLS if self.ssb else [])
        self.tools = self.gepa.apply_tools(raw_tools) if self.gepa else raw_tools
        if self.gepa:
            completed = [key for key in self.admitted if key not in self.format_errors]
            self.gepa.before_prepare(raw, completed_ids=completed)
        if self.skill:
            self.skill.before_prepare(raw)
        try:
            prepared = self.pipeline.prepare(raw)
            if self.gepa:
                prepared = self.gepa.outbound(prepared)
            if self.skill:
                prepared = self.skill.outbound(prepared)
            outbound = llm.api_messages(prepared)
            size = self.count(outbound)
            if size > self.input:
                raise ContextWindowExceededError("CodeBuddy outbound request exceeds declared input limit")
            self.reserve()
            self.requests.append(self.pipeline.request_record(raw, outbound, False, size))
            if self.gepa:
                self.gepa.audit(outbound, tools=self.tools)
            if self.skill:
                self.skill.audit(outbound)
            if self.smoke:
                call = next(self.smoke_calls, None)
                if call:
                    name, args = call
                    args = resolve_smoke_call(name, args, raw)
                    response = scripted_response(self.model, call=(name, args), call_id=str(uuid4()))
                else:
                    response = scripted_response(self.model, summary=True, content="Finished")
            else:
                response = self.transport.request(outbound, tools=self.tools)
        except llm.DeadlineExceeded as error:
            raise StopDecision(ExitStatus.TIME_EXCEEDED, reason=str(error)) from None
        self.charge(response)
        body = response.model_dump(exclude_none=True)
        msg = body["choices"][0]["message"]
        calls = msg.get("tool_calls", [])
        original = deepcopy(msg)
        logical_names = self._translate_calls(calls, frame)
        self.ledger.release(calls, logical_names=logical_names)
        self.admitted = [call["id"] for call in calls]
        self.messages.append(dict(original, extra={"response": {"usage": body.get("usage", {})}}))
        return {"response": body}

    def _translate_calls(self, calls, frame):
        """Translate the CLI copy only. Keep original calls for history and audit."""
        schemas = {tool["function"]["name"]: tool["function"] for tool in self.tools}
        logical_names = {}
        for call in calls:
            key, fn = call["id"], call["function"]
            name = fn["name"]
            logical_names[key] = name
            # Shared spreadsheet seeds and transferred candidates can use lowercase bash.
            alias = self.ssb and name == "bash" and "Bash" in schemas
            if name in schemas and not alias and not (self.ssb and name in ("view_xlsx", "submit")):
                continue
            self.translated[key] = deepcopy(call)
            if not alias and name not in schemas:
                error = f"Error: Command {name!r} not found in list of available commands."
            else:
                schema = schemas["Bash" if alias else name]["parameters"]
                args, error = _validate_tool_args(schema, fn.get("arguments"))
                if alias and not error and not isinstance(args.get("command"), str):
                    error = "Error: Expected a command string."
            if error:
                self.format_errors.add(key)
                call["function"] = _bash_error(name, error)
            elif alias:
                fn["name"] = logical_names[key] = "Bash"
            else:
                if name == "view_xlsx":
                    values = [str(args[k]) for k in schema["properties"] if k in args]
                    command = shlex.join([frame["viewer_path"], *values])
                else:
                    command = "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"
                call["function"] = {"name": "Bash", "arguments": json.dumps({"command": command, "description": name})}
        return logical_names

    def event(self, event):
        if event["type"] == "result":
            self.result = event
        if event["type"] == "user":
            for block in event.get("message", {}).get("content", []):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    raw = block.get("_meta", {}).get("rawResponse", {})
                    content = block.get("content", "")
                    if isinstance(content, list):
                        content = "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
                    timed_out = bool(raw.get("interrupted") and raw.get("signal") in ("SIGTERM", "SIGKILL"))
                    key = block["tool_use_id"]
                    extra = {"returncode": raw.get("exitCode"), "raw_output": content, "timed_out": timed_out}
                    if key in self.format_errors:
                        extra["interrupt_type"] = "FormatError"
                    self.messages.append(dict(role="tool", tool_call_id=key, content=content, extra=extra))

    def finish(self, frame):
        self.settle(frame["outcomes"])
        if self.status:
            return
        result = self.result or {}
        if result.get("subtype") == "success" and result.get("is_error") is False and frame["returncode"] == 0:
            self.status = "Submitted"
        elif any(re.fullmatch(r"Max turns \(\d+\) exceeded", e) for e in result.get("errors", [])):
            self.status = "LimitsExceeded"
        elif 0 < self.config["agent"].get("wall_time_limit_seconds", 0) <= time.monotonic() - self.started:
            self.status = "TimeExceeded"
        else:
            stderr = frame.get("stderr")
            detail = f", stderr={stderr}" if stderr else ""
            raise RuntimeError(f"CodeBuddy failed: result={result.get('subtype')}, exit={frame['returncode']}{detail}")

    def trajectory(self):
        ledger = self.ledger
        info = {"exit_status": self.status or "Other", "engineering_smoke": self.smoke,
                "codebuddy_version": "2.109.3", "parallel_policy": PARALLEL_POLICY,
                "native_auto_compaction": False, "cost_estimate_available": bool(self.calls and self.known_cost),
                "config": {"model": {"model_name": self.model}},
                "model_stats": {"api_calls": self.calls, "instance_cost": self.cost},
                "execution": {"tool_calls": sum(ledger.tools.values()), "tool_calls_by_name": dict(ledger.tools),
                              "command_timeouts": len(ledger.timeouts), "timeout_call_ids": ledger.timeouts,
                              "agent_elapsed_seconds": time.monotonic() - self.started},
                "context_management": {"context_requests": self.requests, "summary_usage": self.summaries,
                    "observation_truncation": self.pipeline.truncator.events,
                    "context_compaction": self.pipeline.compactor.events if self.pipeline.compactor else []}}
        if self.gepa:
            info["gepa_context"] = {"exposure_log": self.gepa.log}
        if self.skill:
            info["skillopt_context"] = self.skill.serialize()
        return {"messages": self.messages, "info": info, "trajectory_format": "codebuddy-chat-1"}
