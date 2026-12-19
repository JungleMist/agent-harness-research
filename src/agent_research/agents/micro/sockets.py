"""micro sockets: defaults are plain (no-op context, bash tool, marker submission).

Extensions bind neutral pool modules (optimizations/, tools/) to these sockets.
"""
from __future__ import annotations

import json
import logging
import time
from copy import deepcopy

from jinja2 import StrictUndefined, Template

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common.llm import api_messages, count_tokens
from agent_research.tools.function_calls import ParseError

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
# Plain defaults reproduce the pinned mini defaults so the two harnesses stay comparable.
PLAIN_BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Execute a bash command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
                   "required": ["command"]}}}
PLAIN_OBSERVATION_TEMPLATE = (
    "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
    "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>")


class Transport:
    """transport.request: chat request -> (assistant message with extra, raw response)."""

    def __init__(self, chat, tools):
        self.chat, self.tools = chat, tools

    def query(self, history):
        from agent_research.common.llm import DeadlineExceeded
        try:
            response = self.chat.request(api_messages(history), tools=self.tools)
        except DeadlineExceeded as error:
            raise StopDecision(ExitStatus.TIME_EXCEEDED, {"role": "exit", "content": str(error),
                               "extra": {"exit_status": "TimeExceeded", "submission": ""}}) from None
        cost = self.chat.cost(response)
        message = response.choices[0].message.model_dump()
        message["extra"] = {"response": response.model_dump(), **cost, "timestamp": time.time()}
        return message, response

    def count(self, history):
        return count_tokens(self.chat.model_name, api_messages(history), self.tools)

    def serialize(self):
        return {key: value for key, value in self.chat.serialize().items() if key not in {"request_attempts", "request_events"}}

    def info(self):
        data = self.chat.serialize()
        return {"request_attempts": data["request_attempts"], "request_events": data["request_events"]}


class PlainParser:
    """parser.actions: every bash tool call becomes one action."""

    def parse(self, response):
        calls = response.choices[0].message.tool_calls or []
        if not calls:
            raise ParseError("No tool calls found in the response. Every response MUST include at least one tool call.")
        actions = []
        for call in calls:
            error = ""
            args = {}
            try:
                args = json.loads(call.function.arguments)
            except Exception as exc:
                error = f"Error parsing tool call arguments: {exc}."
            if call.function.name != "bash":
                error += f"Unknown tool '{call.function.name}'."
            if not isinstance(args, dict) or "command" not in args:
                error += "Missing 'command' argument in bash tool call."
            if error:
                raise ParseError(error.strip())
            actions.append({"command": args["command"], "tool_call_id": call.id})
        return actions


class PlainObserver:
    """observation.format: one tool message per action, raw output kept in extra."""

    def __init__(self, template=PLAIN_OBSERVATION_TEMPLATE):
        self.template = template

    def render(self, message, outputs, variables):
        result = []
        for action, output in zip(message["extra"]["actions"], outputs):
            result.append({"role": "tool", "tool_call_id": action["tool_call_id"],
                "content": Template(self.template, undefined=StrictUndefined).render(output=output, **variables),
                "extra": {"raw_output": output.get("output", ""), "returncode": output.get("returncode"),
                          "timestamp": time.time(), "exception_info": output.get("exception_info"),
                          **output.get("extra", {})}})
        return result


class NoContext:
    gepa = None
    skillopt = None
    """context.prepare: send the stored history unchanged."""

    def prepare(self, messages):
        return messages

    def query(self, transport, history):
        if self.gepa:
            self.gepa.before_prepare(history)
            history = self.gepa.outbound(history)
            self.gepa.audit(api_messages(history), tools=transport.tools)
        if self.skillopt:
            self.skillopt.before_prepare(history)
            history = self.skillopt.outbound(history)
            self.skillopt.audit(api_messages(history))
        return transport.query(history)

    def serialize(self):
        return {}


class SubmissionMarker:
    """termination.stop: first output line is the marker and the command succeeded."""

    def check(self, action, output):
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == SUBMIT_MARKER and output.get("returncode") == 0:
            submission = "".join(lines[1:])
            raise StopDecision(ExitStatus.SUBMITTED, {"role": "exit", "content": submission,
                               "extra": {"exit_status": "Submitted", "submission": submission}})


# Optional tool, prompt and context bindings.

class SpreadsheetParser:
    def __init__(self, tools, format_error_template):
        self.tools, self.template = tools, format_error_template

    def parse(self, response):
        from agent_research.tools.spreadsheet import parse_actions
        return parse_actions(response, self.template, tools=self.tools)


class PromptObserver:
    def __init__(self, prompts):
        self.prompts = prompts

    def render(self, message, outputs, variables):
        from agent_research.prompts import render_observations
        return render_observations(self.prompts, message, outputs, variables)


class ManagedContext:
    gepa = None
    skillopt = None
    """LastNObservations + compaction; summaries are tool-free requests on the shared budget.

    Budget, deadline and context failures end the run as the source harness does:
    gradable LimitsExceeded/TimeExceeded exits carrying baseline_exit_reason.
    """

    def __init__(self, options, prompts, transport, budget, max_input_tokens):
        from agent_research.optimizations.context_management import ContextPipeline
        self.options, self.transport, self.budget = options, transport, budget
        self.summary_usage, self.context_requests = [], []
        self.max_input_tokens = max_input_tokens
        self.pipeline = ContextPipeline(last_n=options.last_n_observations, compaction=options.context_compaction,
            max_input_tokens=max_input_tokens, count_tokens=transport.count, summarize=self.summarize,
            logger=logging.getLogger(__name__), summary_instruction=prompts.get("summary_instruction"), observation_truncation=options.observation_truncation)

    @staticmethod
    def _stop(error):
        from agent_research.optimizations.context_management import CostLimitExceededError
        is_time = isinstance(error, CostLimitExceededError) and error.reason == "time"
        reason = ("exit_time" if is_time else "exit_cost_or_calls") if isinstance(error, CostLimitExceededError) else "exit_context"
        status = ExitStatus.TIME_EXCEEDED if is_time else ExitStatus.LIMITS_EXCEEDED
        return StopDecision(status, {"role": "exit", "content": str(error), "extra": {
            "exit_status": status.value, "submission": "", "baseline_exit_reason": reason}}, reason=reason)

    def prepare(self, messages):
        from agent_research.optimizations.context_management import ContextWindowExceededError, CostLimitExceededError
        try:
            if self.gepa:
                self.gepa.before_prepare(messages)
            if self.skillopt:
                self.skillopt.before_prepare(messages)
            return self.pipeline.prepare(messages)
        except (ContextWindowExceededError, CostLimitExceededError) as error:
            raise self._stop(error) from error

    def query(self, transport, history):
        """One emergency shrink and retry when the provider rejects the context as too long."""
        import litellm
        from agent_research.optimizations.context_management import ContextWindowExceededError
        current = history
        for attempt in range(2):
            outbound = self.gepa.outbound(current) if self.gepa else current
            outbound = self.skillopt.outbound(outbound) if self.skillopt else outbound
            if self.gepa:
                self.gepa.audit(api_messages(outbound), tools=transport.tools)
            if self.skillopt:
                self.skillopt.audit(api_messages(outbound))
            self.context_requests.append(self.pipeline.request_record(current, api_messages(outbound), bool(attempt),
                                                                      transport.count(outbound)))
            try:
                return transport.query(outbound)
            except litellm.ContextWindowExceededError:
                try:
                    if attempt:
                        raise ContextWindowExceededError("Model rejected the compressed context") from None
                    current = self.pipeline.after_rejection(current)
                except ContextWindowExceededError as error:
                    raise self._stop(error) from None
        raise AssertionError("unreachable")

    def summarize(self, prompt, max_tokens):
        from agent_research.common.llm import DeadlineExceeded
        from agent_research.optimizations.context_management import CostLimitExceededError, summary_usage_entry
        try:
            self.budget.reserve("summary")
        except StopDecision as decision:
            raise CostLimitExceededError("Agent model-call/cost budget exhausted",
                reason="time" if decision.status is ExitStatus.TIME_EXCEEDED else "budget") from None
        try:
            response = self.transport.chat.request([{"role": "user", "content": prompt}], tools=None, max_tokens=max_tokens)
        except DeadlineExceeded as error:
            raise CostLimitExceededError(str(error), reason="time") from error
        cost = self.transport.chat.cost(response)
        content, entry = summary_usage_entry(self.transport.chat.model_name, prompt, response, cost)
        self.summary_usage.append(entry)
        self.budget.charge(cost["cost"])
        return content

    def serialize(self):
        from agent_research.optimizations.context_management import context_provenance
        compactor = self.pipeline.compactor
        return {"context_management": {"configuration": self.options.model_dump(),
            "context_compaction": compactor.events if compactor else [],
            "observation_truncation": deepcopy(self.pipeline.truncator.events),
            "context_requests": deepcopy(self.context_requests), "summary_usage": deepcopy(self.summary_usage),
            "max_input_tokens": self.max_input_tokens, "source": context_provenance()}}
