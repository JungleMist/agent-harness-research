"""The micro loop: query -> parse -> execute -> observe -> check. Everything else is a socket.

Guard rail: features never enter this file; they become sockets (agents/micro/sockets.py).
The saved trajectory uses the chat-trajectory layout read by common/task_metrics.py.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from jinja2 import StrictUndefined, Template

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.tools.function_calls import ParseError


class Budget:
    """Ledger socket: action and auxiliary model calls share one call/cost/time budget."""

    def __init__(self, step_limit=0, cost_limit=0.0, wall_time_limit_seconds=0, exit_reasons=False):
        self.step_limit, self.cost_limit, self.wall = step_limit, cost_limit, wall_time_limit_seconds
        self.exit_reasons = exit_reasons  # Extensions that report baseline_exit_reason on budget exits.
        self.calls, self.cost, self.started = 0, 0.0, time.time()

    def _stop(self, status, content, reason):
        extra = {"exit_status": status.value, "submission": ""}
        if self.exit_reasons:
            extra["baseline_exit_reason"] = reason
        return StopDecision(status, {"role": "exit", "content": content if self.exit_reasons else status.value,
                                     "extra": extra}, reason=reason)

    def check(self):
        if 0 < self.step_limit <= self.calls or 0 < self.cost_limit <= self.cost:
            raise self._stop(ExitStatus.LIMITS_EXCEEDED, "Agent model-call/cost budget exhausted", "exit_cost_or_calls")
        if 0 < self.wall <= int(time.time() - self.started):
            raise self._stop(ExitStatus.TIME_EXCEEDED, "Agent wall-time budget exhausted", "exit_time")

    def reserve(self, kind):
        self.check()
        self.calls += 1

    def charge(self, cost):
        self.cost += cost


class MicroLoop:
    def __init__(self, *, transport, executor, parser, observer, context, terminations, budget,
                 system_template, instance_template, max_consecutive_format_errors=3, output_path=None, extra_info=None):
        self.transport, self.executor, self.parser, self.observer = transport, executor, parser, observer
        self.context, self.terminations, self.budget = context, terminations, budget
        self.templates = {"system": system_template, "instance": instance_template}
        self.max_format_errors = max_consecutive_format_errors
        self.output_path = Path(output_path) if output_path else None
        self.extra_info = extra_info or {}
        self.messages: list[dict] = []

    def _render(self, name, variables):
        return Template(self.templates[name], undefined=StrictUndefined).render(**variables)

    def run(self, task: str, **task_vars) -> dict:
        variables = {**self.executor.get_template_vars(), "task": task, **task_vars}
        self.messages = [{"role": "system", "content": self._render("system", variables)},
                         {"role": "user", "content": self._render("instance", variables)}]
        format_errors = 0
        while self.messages[-1].get("role") != "exit":
            try:
                self.step(variables)
                format_errors = 0
            except ParseError as error:
                format_errors += 1
                self.messages.append({"role": "user", "content": str(error), "extra": {"interrupt_type": "FormatError"}})
                if 0 < self.max_format_errors <= format_errors:
                    self.messages.append({"role": "exit", "content": "RepeatedFormatError",
                                          "extra": {"exit_status": "RepeatedFormatError", "submission": ""}})
            except StopDecision as decision:
                self.messages.extend(decision.messages)
            except Exception as error:
                self.messages.append({"role": "exit", "content": str(error), "extra": {
                    "exit_status": type(error).__name__, "submission": "", "exception_str": str(error),
                    "traceback": traceback.format_exc()}})
                raise
            finally:
                self.save()
        return self.messages[-1].get("extra", {})

    def step(self, variables):
        self.budget.check()
        history = self.context.prepare(self.messages)                       # query
        self.budget.reserve("action")  # Auxiliary calls made while preparing count first.
        message, response = self.context.query(self.transport, history)
        self.budget.charge(message["extra"].get("cost", 0.0))
        try:
            actions = self.parser.parse(response)                           # parse
        except ParseError:
            self.messages.append(message)
            raise
        message["extra"]["actions"] = actions
        self.messages.append(message)
        outputs = []
        for action in actions:
            outputs.append(self.executor.execute(action))                  # execute
            for termination in self.terminations:                           # check (a submit is not observed)
                termination.check(action, outputs[-1])
        self.messages.extend(self.observer.render(message, outputs, variables))  # observe

    def serialize(self) -> dict:
        last = self.messages[-1].get("extra", {}) if self.messages else {}
        info = {"model_stats": {"instance_cost": self.budget.cost, "api_calls": self.budget.calls},
                "exit_status": last.get("exit_status", ""), "submission": last.get("submission", ""),
                "config": {"model": self.transport.serialize(), "environment": self.executor.serialize().get("info", {})}}
        for source in (self.executor.serialize(), self.context.serialize(), self.transport.info()):
            for key, value in (source.get("info", source) or {}).items():
                if key == "config":
                    continue
                if isinstance(value, dict) and isinstance(info.get(key), dict):
                    info[key] = {**info[key], **value}
                else:
                    info[key] = value
        extra = dict(self.extra_info)
        info["config"].update(extra.pop("config", {}))
        info.update(extra)
        return {"info": info, "messages": self.messages, "trajectory_format": "micro-chat-1"}

    def save(self) -> dict:
        data = self.serialize()
        if self.output_path:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(json.dumps(data, indent=2))
        return data
