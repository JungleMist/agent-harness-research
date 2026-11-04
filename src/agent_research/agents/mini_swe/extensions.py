"""mini translation of the SpreadsheetBench SWE extension (optimizations/spreadsheetbench.py).

DefaultAgent.run, parsing bookkeeping, save and exception machinery remain upstream.
The query hook and model/environment interfaces bind the neutral context pipeline,
tools and observation templates; the agent is the summary-call Ledger.
"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import time

import litellm

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import LimitsExceeded, TimeExceeded
from minisweagent.models import GLOBAL_MODEL_STATS

from agent_research.agents.mini_swe.adapter import CredentialSafeLitellmModel
from agent_research.agents.mini_swe.spreadsheet_tools import RESOURCE_ROOT, parse_actions
from agent_research.common.llm import count_tokens
from agent_research.common.smoke import SMOKE_SUMMARY, resolve_smoke_call, scripted_response, spreadsheet_smoke_calls
from agent_research.optimizations.context_management import (
    ContextPipeline, ContextWindowExceededError, CostLimitExceededError, summary_usage_entry,
)
from agent_research.optimizations.spreadsheetbench import SpreadsheetHarnessConfig
from agent_research.tools.spreadsheet import render_observations, tool_schemas

__all__ = ["SpreadsheetHarnessConfig", "SpreadsheetModel", "SpreadsheetAgent", "ScriptedSpreadsheetModel"]


class SpreadsheetModel(CredentialSafeLitellmModel):
    def __init__(self, *, harness, prompts, max_input_tokens, max_output_tokens, **kwargs):
        for name, value in (("max_input_tokens", max_input_tokens), ("max_output_tokens", max_output_tokens)):
            if type(value) is not int or value <= (2 if name == "max_input_tokens" else 0):
                raise ValueError(f"Spreadsheet baseline requires model.{name} in the selected model YAML")
        self.harness = SpreadsheetHarnessConfig.model_validate(harness)
        self.tools = tool_schemas(self.harness.tools)
        self.prompts = deepcopy(prompts)
        super().__init__(max_output_tokens=max_output_tokens, **kwargs)
        self.max_input_tokens = max_input_tokens
        self.ledger = None  # The agent's shared call/cost budget.
        self.summary_usage = []
        self.context_requests = []
        self.summary_costs = []
        self.pipeline = ContextPipeline(last_n=self.harness.last_n_observations,
            compaction=self.harness.context_compaction, max_input_tokens=max_input_tokens,
            count_tokens=lambda history: self.count_tokens(history),
            summarize=lambda prompt, limit: self.summarize_context(prompt, limit),
            logger=logging.getLogger(__name__), summary_instruction=prompts.get("summary_instruction"))
        self.context = self.pipeline.compactor

    def _request(self, messages, **kwargs):
        summary = kwargs.pop("_summary", False)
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
        return parse_actions(response, self.prompts.get("format_error_template"), tools=self.tools)

    def _prepare_messages_for_api(self, messages):
        # SWE-only tags are needed by the compactor, but are never sent to the API.
        cleaned = [{k:v for k,v in item.items() if k not in {"message_type", "tags", "is_demo"}} for item in messages]
        return super()._prepare_messages_for_api(cleaned)

    def count_tokens(self, history):
        return count_tokens(self.config.model_name, self._prepare_messages_for_api(history), self.tools)

    def prepare_context(self, messages):
        return self.pipeline.prepare(messages)

    def query(self, messages, **kwargs):
        current = messages
        for attempt in range(2):
            prepared = self._prepare_messages_for_api(current)
            self.context_requests.append(self.pipeline.request_record(current, prepared, bool(attempt), self.count_tokens(current)))
            try:
                return super().query(current, **kwargs)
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
        return render_observations(self.prompts, message, outputs, template_vars)

    def serialize(self):
        result = super().serialize()
        result["info"]["baseline"] = {"name":"spreadsheetbench_swe",
            "configuration":self.harness.model_dump(), "context_compaction":self.context.events if self.context else [],
            "context_requests":deepcopy(self.context_requests), "summary_usage":deepcopy(self.summary_usage),
            "max_input_tokens":self.max_input_tokens,"max_output_tokens":self.max_output_tokens,
            "source":json.loads((RESOURCE_ROOT/"provenance.json").read_text())}
        return result


class SpreadsheetAgent(DefaultAgent):
    """Override the supported query hook; use upstream run/step and raw history storage."""
    def __init__(self,model,env,**kwargs):
        super().__init__(model,env,**kwargs)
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


class ScriptedSpreadsheetModel(SpreadsheetModel):
    """Deterministic tool-use smoke, never evidence of spreadsheet-solving ability."""
    def __init__(self, *, task_context, **kwargs):
        self.calls = spreadsheet_smoke_calls(task_context, (kwargs.get("harness") or {}).get("tools", "spreadsheet"))
        self.sequence = 0
        super().__init__(**kwargs)

    def _request(self,messages,**kwargs):
        if kwargs.get("_summary"):
            return scripted_response(self.config.model_name, content=SMOKE_SUMMARY, summary=True)
        name,args=next(self.calls)
        self.sequence+=1
        return scripted_response(self.config.model_name, call=(name, resolve_smoke_call(name, args, messages)),
                                 call_id=f"ssb-smoke-{self.sequence}", content="Engineering smoke tool check.")
