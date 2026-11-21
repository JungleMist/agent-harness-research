"""Shared command timeout feedback and execution accounting, independent of profiles.

The third consecutive timeout raises a neutral StopDecision; each harness translates it.
"""
from collections import Counter
import re
import subprocess
import time

from jinja2 import StrictUndefined, Template
from agent_research.agents.base import ExitStatus, StopDecision

MAX_CONSECUTIVE_TIMEOUTS = 3
DEFAULT_TIMEOUT_TEMPLATE = (
    "Command timed out after {{ timeout }} seconds and was cancelled. "
    "Try a shorter or different command. Command: {{ command }}"
)


def is_command_timeout(error):
    # Harbor Docker (0.22 and 0.25) wraps asyncio.TimeoutError in this exact RuntimeError.
    # Do not turn other runtime failures or model/API timeouts into command feedback.
    return isinstance(error, (TimeoutError, subprocess.TimeoutExpired)) or (
        type(error) is RuntimeError and re.fullmatch(r"Command timed out after [0-9.eE+\-]+ seconds", str(error)) is not None
    )


class ExecutionEnvironment:
    def __init__(self, environment, *, max_consecutive_timeouts=MAX_CONSECUTIVE_TIMEOUTS,
                 timeout_template=DEFAULT_TIMEOUT_TEMPLATE, archive_observations=False):
        if max_consecutive_timeouts != MAX_CONSECUTIVE_TIMEOUTS:
            raise ValueError("Command timeouts use a global limit of 3 consecutive timeouts")
        self.archive_observations = archive_observations
        self.environment = environment
        self.config = environment.config
        self.max_consecutive_timeouts = MAX_CONSECUTIVE_TIMEOUTS
        self.timeout_template = timeout_template
        self.consecutive_timeouts = 0
        self.events = []
        self.tool_calls = Counter()
        self.tool_seconds = 0.0
        self.started = time.monotonic()

    def execute(self, action, cwd="", *, timeout=None):
        started = time.monotonic()
        self.tool_calls[action.get("tool") or "bash"] += 1
        limit = self.config.timeout if timeout is None else timeout
        command = action.get("command", "")
        try:
            try:
                result = self.environment.execute(action, cwd=cwd, timeout=timeout)
            except Exception as error:
                if not is_command_timeout(error):
                    raise
                partial = getattr(error, "output", "") or ""
                if isinstance(partial, bytes):
                    partial = partial.decode("utf-8", errors="replace")
                result = {"output": partial, "returncode": -1, "exception_info": str(error),
                          "extra": {"exception_type": type(error).__name__, "timed_out": True}}
            if self.archive_observations:
                from agent_research.optimizations.observation import archive_output
                result = archive_output(self.environment, result, cwd)
            extra = result.get("extra") or {}
            timed_out = extra.get("timed_out") is True or extra.get("exception_type") in {
                "TimeoutExpired", "TimeoutError", "CommandTimeoutError"}
            if not timed_out:
                self.consecutive_timeouts = 0  # Includes a completed nonzero-exit command.
                return result
            self.consecutive_timeouts += 1
            self.events.append({"event": "command_timeout", "count": self.consecutive_timeouts,
                                "command": command, "timeout": limit})
            feedback = Template(self.timeout_template, undefined=StrictUndefined).render(command=command, timeout=limit)
            partial = result.get("output", "")
            text = (partial + "\n" if partial else "") + feedback
            details = {**extra, "timed_out": True, "consecutive_timeouts": self.consecutive_timeouts,
                       "timeout_seconds": limit}
            output = dict(result, output=text, extra=details)
            if self.consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS:
                # Keep even the final command's observation in the saved conversation.
                observation = {"role": "tool", "content": text, "extra": {
                    **details, "raw_output": text, "returncode": output.get("returncode"),
                    "exception_info": output.get("exception_info", ""), "timestamp": time.time()}}
                if action.get("tool_call_id"):
                    observation["tool_call_id"] = action["tool_call_id"]
                raise StopDecision(ExitStatus.TIME_EXCEEDED, observation, {"role": "exit", "content": "Exit due to 3 consecutive command timeouts",
                    "extra": {"exit_status": "TimeExceeded", "submission": "", "exit_reason": "exit_command_timeout",
                              "baseline_exit_reason": "exit_command_timeout"}}, reason="exit_command_timeout")
            return output
        finally:
            self.tool_seconds += time.monotonic() - started

    def get_template_vars(self, **kwargs):
        return self.environment.get_template_vars(**kwargs)

    def serialize(self):
        result = self.environment.serialize()
        result.setdefault("info", {})["execution"] = {
            "tool_calls": sum(self.tool_calls.values()), "tool_calls_by_name": dict(self.tool_calls),
            "command_timeouts": len(self.events), "consecutive_timeouts": self.consecutive_timeouts,
            "command_timeout_events": list(self.events), "tool_elapsed_seconds": self.tool_seconds,
            "agent_elapsed_seconds": time.monotonic() - self.started,
        }
        return result
