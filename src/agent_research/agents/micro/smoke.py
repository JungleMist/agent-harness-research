"""Scripted chat transport for micro engineering smoke; never a model result."""
from agent_research.common.smoke import (SMOKE_COMMANDS, SMOKE_SUMMARY, resolve_smoke_call, scripted_response,
                                         spreadsheet_smoke_calls)

SMOKE_MODEL = "openai/harness-smoke"


class ScriptedChat:
    """Same interface as common.llm.ChatTransport; zero usage, unknown cost."""

    def __init__(self, calls=None):
        self.model_name = SMOKE_MODEL
        self.calls = calls if calls is not None else iter(("bash", {"command": c}) for c in SMOKE_COMMANDS)
        self.sequence = 0
        self.content = "Deterministic engineering smoke test."
        self.prefix = "smoke-"

    @classmethod
    def spreadsheet(cls, task_context, tools):
        chat = cls(spreadsheet_smoke_calls(task_context, tools))
        chat.content = "Engineering smoke tool check."
        chat.prefix = "ssb-smoke-"  # Same ids as the mini scripted model, for parity checks.
        return chat

    def request(self, messages, *, tools=None, **kwargs):
        if tools is None:
            return scripted_response(self.model_name, content=SMOKE_SUMMARY, summary=True)
        name, args = next(self.calls)
        self.sequence += 1
        return scripted_response(self.model_name, call=(name, resolve_smoke_call(name, args, messages)),
                                 call_id=f"{self.prefix}{self.sequence}", content=self.content)

    def cost(self, response):
        return {"cost": 0.0, "cost_available": False}

    def serialize(self):
        return {"model_name": self.model_name, "model_kwargs": {}, "cost_tracking": "ignore_errors",
                "request_attempts": self.sequence, "request_events": []}
