"""Bind independent tools, context management and prompts to mini-SWE hooks."""
from __future__ import annotations

from copy import deepcopy
import logging
import time

import litellm

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, LimitsExceeded, Submitted, TimeExceeded
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.litellm_model import BASH_TOOL

from agent_research.agents.mini_swe.adapter import CredentialSafeLitellmModel
from agent_research.common.llm import count_tokens
from agent_research.common.smoke import SMOKE_COMMANDS, SMOKE_SUMMARY, resolve_smoke_call, scripted_response, spreadsheet_smoke_calls
from agent_research.optimizations.context_management import (
    ContextManagementConfig, ContextPipeline, ContextWindowExceededError, CostLimitExceededError, context_provenance,
    input_limit, summary_usage_entry,
)
from agent_research.prompts import render_observations
from agent_research.tools.function_calls import ParseError, parse_function_call


class ComposedModel(CredentialSafeLitellmModel):
    def __init__(self, *, gepa=None, skillopt=None, context_options=None, ssb_tools=False, prompts=None, max_input_tokens=None, **kwargs):
        super().__init__(**kwargs)
        self.tools = [deepcopy(BASH_TOOL)]
        if ssb_tools:
            from agent_research.tools.spreadsheet import tool_schemas
            self.tools = tool_schemas(BASH_TOOL)
        self.gepa = gepa
        if self.gepa:
            self.tools = self.gepa.apply_tools(self.tools)
        self.skillopt = skillopt
        self.ssb_tools = ssb_tools
        self.prompts = deepcopy(prompts or {})
        self.max_input_tokens = max_input_tokens
        self.ledger = None
        self.summary_usage = []
        self.context_requests = []
        self.summary_costs = []
        self.context_options = ContextManagementConfig.model_validate(context_options) if context_options is not None else None
        self.pipeline = None
        if self.context_options is not None:
            self.max_input_tokens = input_limit({"max_input_tokens": self.max_input_tokens})
            self.pipeline = ContextPipeline(
                last_n=self.context_options.last_n_observations,
                compaction=self.context_options.context_compaction, max_input_tokens=max_input_tokens,
                count_tokens=lambda history: self.count_tokens(history), summarize=self.summarize_context,
                logger=logging.getLogger(__name__), summary_instruction=self.prompts.get("summary_instruction"), observation_truncation=self.context_options.observation_truncation)
        self.context = self.pipeline.compactor if self.pipeline else None

    def _request(self, messages, **kwargs):
        summary = kwargs.pop("_summary", False)
        if not summary and not self.ssb_tools and not (self.gepa and self.gepa.has_tool_slots):
            return super()._request(messages, **kwargs)
        options = self.config.model_kwargs | kwargs
        if summary:
            options.pop("tools", None)
            options.pop("tool_choice", None)
        else:
            options["tools"] = deepcopy(self.tools)
        # The declared cap applies on every provider (source SWE-agent set it only for
        # anthropic/); explicit kwargs such as the summary cap win.
        if self.max_output_tokens:
            options.setdefault("max_tokens", self.max_output_tokens)
        return litellm.completion(model=self.config.model_name, messages=messages, **options)

    def _parse_actions(self, response):
        template = self.prompts.get("format_error_template")
        if self.ssb_tools:
            from agent_research.agents.mini_swe.spreadsheet_tools import parse_actions
            return parse_actions(response, template, tools=self.tools)
        if template is None:
            return super()._parse_actions(response)
        try:
            call_id, name, args = parse_function_call(response, self.tools, template)
        except ParseError as error:
            raise FormatError({"role": "user", "content": str(error),
                               "extra": {"interrupt_type": "FormatError"}}) from None
        return [{"command": args["command"], "tool_call_id": call_id, "tool": name, "arguments": args}]

    def _prepare_messages_for_api(self, messages):
        # SWE-only tags are needed by the compactor, but are never sent to the API.
        cleaned = [{k:v for k,v in item.items() if k not in {"message_type", "tags", "is_demo"}} for item in messages]
        return super()._prepare_messages_for_api(cleaned)

    def count_tokens(self, history):
        return count_tokens(self.config.model_name, self._prepare_messages_for_api(history), self.tools)

    def prepare_context(self, messages):
        if self.gepa:
            self.gepa.before_prepare(messages)
        if self.skillopt:
            self.skillopt.before_prepare(messages)
        return self.pipeline.prepare(messages) if self.pipeline else messages

    def query(self, messages, **kwargs):
        if self.pipeline is None:
            if self.gepa:
                self.gepa.before_prepare(messages)
                messages = self.gepa.outbound(messages)
                self.gepa.audit(self._prepare_messages_for_api(messages), tools=self.tools)
            if self.skillopt:
                self.skillopt.before_prepare(messages)
                messages = self.skillopt.outbound(messages)
                self.skillopt.audit(self._prepare_messages_for_api(messages))
            return super().query(messages, **kwargs)
        current = messages
        for attempt in range(2):
            outbound = self.gepa.outbound(current) if self.gepa else current
            outbound = self.skillopt.outbound(outbound) if self.skillopt else outbound
            prepared = self._prepare_messages_for_api(outbound)
            if self.gepa:
                self.gepa.audit(prepared, tools=self.tools)
            if self.skillopt:
                self.skillopt.audit(prepared)
            self.context_requests.append(self.pipeline.request_record(current, prepared, bool(attempt), self.count_tokens(outbound)))
            try:
                return super().query(outbound, **kwargs)
            except litellm.ContextWindowExceededError:
                if attempt or self.context is None:
                    raise ContextWindowExceededError("Model rejected the compressed context") from None
                current = self.context.emergency(current)
        raise AssertionError("unreachable")

    def summarize_context(self, prompt, max_tokens):
        if self.ledger is not None:
            self.ledger.reserve("summary")
        try:
            response = self._query([{"role":"user", "content":prompt}], _summary=True, max_tokens=max_tokens)
        except TimeExceeded as error:
            raise CostLimitExceededError(str(error), reason="time") from error
        cost_info = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_info["cost"])
        content, entry = summary_usage_entry(self.config.model_name, prompt, response, cost_info)
        self.summary_usage.append(entry)
        self.summary_costs.append(cost_info)
        if self.ledger is not None:
            self.ledger.charge(cost_info["cost"])
        return content

    def format_observation_messages(self, message, outputs, template_vars=None):
        if "next_step_template" in self.prompts:
            return render_observations(self.prompts, message, outputs, template_vars)
        return super().format_observation_messages(message, outputs, template_vars)

    def serialize(self):
        result = super().serialize()
        if self.gepa:
            result["info"]["gepa_context"] = {"exposure_log": self.gepa.log}
        if self.skillopt:
            result["info"]["skillopt_context"] = self.skillopt.serialize()
        if self.pipeline:
            result["info"]["context_management"] = {
                "configuration": self.context_options.model_dump(),
                "context_compaction": self.context.events if self.context else [],
                "observation_truncation": deepcopy(self.pipeline.truncator.events),
                "context_requests": deepcopy(self.context_requests),
                "summary_usage": deepcopy(self.summary_usage),
                "max_input_tokens": self.max_input_tokens,
                "max_output_tokens": self.max_output_tokens,
                "source": context_provenance(),
            }
        return result


class ContextAgent(DefaultAgent):
    """Bind the context pipeline to the upstream query hook and call budget."""

    def __init__(self, model, env, **kwargs):
        super().__init__(model, env, **kwargs)
        model.ledger = self

    # Ledger socket: summary requests share the agent call/cost budget.
    def reserve(self, kind):
        self.reserve_summary_call()

    def charge(self, cost):
        self.cost += cost

    def check_budget(self):
        if ((0<self.config.step_limit<=self.n_calls) or (0<self.config.cost_limit<=self.cost)):
            raise CostLimitExceededError("Agent model-call/cost budget exhausted")
        if 0<self.config.wall_time_limit_seconds<=int(time.time()-self._start_time):
            raise CostLimitExceededError("Agent wall-time budget exhausted",reason="time")

    def reserve_summary_call(self):
        self.check_budget()
        self.n_calls += 1

    def query(self):
        try:
            self.check_budget()
            messages = self.model.prepare_context(self.messages)
            # Summary requests share the agent call/cost budget with action requests.
            self.check_budget()
            self.n_calls += 1
            message = self.model.query(messages)
        except (ContextWindowExceededError,CostLimitExceededError) as error:
            is_time = isinstance(error,CostLimitExceededError) and error.reason=="time"
            reason = "exit_context" if isinstance(error,ContextWindowExceededError) else "exit_time" if is_time else "exit_cost_or_calls"
            exception = TimeExceeded if is_time else LimitsExceeded
            raise exception({"role":"exit","content":str(error),"extra":{
                "exit_status":"TimeExceeded" if is_time else "LimitsExceeded","submission":"", "baseline_exit_reason":reason}}) from error
        self.cost += message.get("extra",{}).get("cost",0.0)
        self.add_messages(message)
        return message


class RepairAgentMixin:
    """Keep one repair response in the same upstream trajectory and tool protocol."""

    def _repair_controller(self):
        from agent_research.agents.mini_swe.environment import WorkbookRepairEnvironment

        environment = self.env
        while environment is not None:
            if isinstance(environment, WorkbookRepairEnvironment):
                return environment
            environment = getattr(environment, "environment", None)
        return None

    @staticmethod
    def _repair_exit(controller):
        selected = controller.state.get("selected_version") or "V1"
        return {
            "role": "exit",
            "content": f"Post-submission workflow completed; selected {selected}.",
            "extra": {
                "exit_status": "Submitted", "submission": "",
                "selected_version": selected,
                "repair_fallback_reason": controller.state.get("fallback_reason"),
            },
        }

    def _check_repair_budget(self):
        if hasattr(self, "check_budget"):
            try:
                self.check_budget()
            except CostLimitExceededError as error:
                is_time = error.reason == "time"
                exception = TimeExceeded if is_time else LimitsExceeded
                raise exception({"role": "exit", "content": str(error), "extra": {
                    "exit_status": "TimeExceeded" if is_time else "LimitsExceeded", "submission": "",
                }}) from error
            return
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded({"role": "exit", "content": "LimitsExceeded", "extra": {
                "exit_status": "LimitsExceeded", "submission": ""}})
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded({"role": "exit", "content": "TimeExceeded", "extra": {
                "exit_status": "TimeExceeded", "submission": ""}})

    def query(self):
        controller = self._repair_controller()
        if controller is None:
            return super().query()
        if controller.terminal_decision is not None:
            raise Submitted(self._repair_exit(controller))
        if not controller.repair_pending:
            # Reserve one slot under the same total cap used by the baseline arm.
            if 0 < self.config.step_limit and self.n_calls >= self.config.step_limit - 1:
                raise LimitsExceeded({"role": "exit", "content": "LimitsExceeded", "extra": {
                    "exit_status": "LimitsExceeded", "submission": "",
                    "repair_slot_reserved": True}})
            return super().query()
        if controller.repair_started:
            controller.finalize_repair(interrupted_reason="second_repair_query_forbidden")
            raise Submitted(self._repair_exit(controller))

        self._check_repair_budget()
        attempts_before = len(getattr(getattr(self.model, "_policy", None), "events", []))
        controller.begin_repair_query(self.n_calls, attempts_before)
        # The raw trajectory remains untouched. A compact, deterministic repair view
        # avoids an additional compaction-summary request on the sole repair turn.
        messages = [*self.messages[:2], *self.messages[-2:]]
        controller.state["repair_context_policy"] = "system_instance_and_failed_submit_without_summary"
        self.n_calls += 1
        try:
            message = self.model.query(messages)
        except Exception:
            controller._persist()
            raise
        controller.complete_repair_query(len(getattr(getattr(self.model, "_policy", None), "events", [])))
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    def execute_actions(self, message):
        controller = self._repair_controller()
        if controller is None:
            return super().execute_actions(message)
        controller.note_baseline_call(self.n_calls)
        if controller.repair_started and controller.terminal_decision is None:
            actions = message.get("extra", {}).get("actions", [])
            if len(actions) != 1 or actions[0].get("tool") != "bash":
                controller.finalize_repair(interrupted_reason="repair_action_not_exactly_one_bash")
                outputs = [{"output": "Repair requires exactly one bash action; retained V1.",
                            "returncode": 1, "exception_info": ""} for _ in actions]
                self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))
                raise Submitted(self._repair_exit(controller))
        result = super().execute_actions(message)
        if controller.repair_started and controller.terminal_decision is not None:
            raise Submitted(self._repair_exit(controller))
        return result

    def step(self):
        controller = self._repair_controller()
        try:
            return super().step()
        except FormatError as error:
            if controller is None or not controller.repair_started or controller.terminal_decision is not None:
                raise
            self.cost += error.messages[0].get("extra", {}).get("cost", 0.0)
            controller.finalize_repair(interrupted_reason="repair_format_error")
            raise Submitted(*error.messages, self._repair_exit(controller)) from None


class RepairDefaultAgent(RepairAgentMixin, DefaultAgent):
    pass


class RepairContextAgent(RepairAgentMixin, ContextAgent):
    pass


class ScriptedComposedModel(ComposedModel):
    """Deterministic engineering smoke with the selected tools and context."""

    def __init__(self, *, task_context, commands=None, repair_smoke=False, **kwargs):
        super().__init__(**kwargs)
        self.calls = (spreadsheet_smoke_calls(task_context, "spreadsheet" if self.ssb_tools else "bash_only")
                      if task_context else iter(("bash", {"command": command}) for command in (commands or SMOKE_COMMANDS)))
        if repair_smoke:
            output = task_context["output_path"]
            repair = (
                "python3 -c \"import shutil; "
                "shutil.copy2('/mnt/spreadsheet_output/r_arm/v1.xlsx', " + repr(output) + ")\""
            )
            self.calls = iter([*self.calls, ("bash", {"command": repair})])
        self.prefix = "ssb-smoke-" if task_context else "smoke-"
        self.thought = "Engineering smoke tool check." if task_context else "Deterministic engineering smoke test."
        self.sequence = 0

    def _request(self, messages, **kwargs):
        if kwargs.get("_summary"):
            return scripted_response(self.config.model_name, content=SMOKE_SUMMARY, summary=True)
        name, args = next(self.calls)
        self.sequence += 1
        return scripted_response(self.config.model_name, call=(name, resolve_smoke_call(name, args, messages)),
                                 call_id=f"{self.prefix}{self.sequence}", content=self.thought)
