"""Harness contract: standard-library only, no third-party or harness names.

Message histories stay OpenAI-chat dictionaries; this module deliberately does not
define a second message model. Each harness translates StopDecision into its own
loop's termination mechanism; that translation is the only harness-specific part.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol


class ExitStatus(str, Enum):
    SUBMITTED = "Submitted"
    LIMITS_EXCEEDED = "LimitsExceeded"
    TIME_EXCEEDED = "TimeExceeded"
    OTHER = "Other"

    @classmethod
    def parse(cls, value: str | None) -> ExitStatus:
        """Unknown statuses (format errors, exception names) map to OTHER."""
        try:
            status = cls(value)
        except ValueError:
            return cls.OTHER
        return cls.OTHER if status is cls.OTHER else status


# Verifier grading is allowed only for these; everything else raises (no grading).
GRADABLE_EXIT_STATUSES = frozenset({"Submitted", "LimitsExceeded", "TimeExceeded"})


class StopDecision(Exception):
    """A neutral request to end the run, carrying the messages to record first."""

    def __init__(self, status: ExitStatus, *messages: dict, reason: str = ""):
        if status is ExitStatus.OTHER:
            raise ValueError("StopDecision requires a gradable exit status")
        self.status = status
        self.messages = messages
        self.reason = reason
        super().__init__(reason or status.value)


# Capability vocabulary used by harness `provides` and module `requires`.
CAPABILITIES = frozenset({
    "transport.request",     # custom model request (tool schemas, tool-free auxiliary requests)
    "context.prepare",       # model-facing history transform before every request
    "budget.ledger",         # auxiliary model calls share the agent call/cost budget
    "parser.actions",        # custom action parsing and format-error feedback
    "observation.format",    # custom observation rendering
    "execution.middleware",  # wrap command execution (timeouts, helper installation)
    "termination.stop",      # StopDecision ends the run with a gradable status
    "loop.control",          # alter the loop itself (restart, branch, rewrite persisted history)
})


@dataclass(frozen=True)
class HarnessManifest:
    name: str
    version: str
    provides: frozenset[str]
    sources: tuple[str, ...]          # repository-relative files recorded as provenance
    native_trajectory: str            # file name of the native chat trajectory
    harbor_agent_name: str            # Harbor agent name (also the legacy run label)
    display_name: str                 # used in errors
    atif_agent_name: str              # ATIF agent.name
    version_key: str                  # Harbor context metadata key for the version
    default_agent_config: str         # repository-relative default agent YAML
    limits: tuple[str, ...] = field(default_factory=tuple)  # documented hard boundaries

    def __post_init__(self):
        unknown = self.provides - CAPABILITIES
        if unknown:
            raise ValueError(f"{self.name}: unknown capabilities {sorted(unknown)}")


class Executor(Protocol):
    """Synchronous command execution; `config.timeout` is the default limit."""
    config: Any

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict: ...
    def get_template_vars(self, **kwargs) -> dict: ...
    def serialize(self) -> dict: ...


class Ledger(Protocol):
    """Shared call/cost budget; reserve raises when the budget is exhausted."""

    def reserve(self, kind: str) -> None: ...
    def charge(self, cost: float) -> None: ...


class HarnessAdapter(Protocol):
    manifest: HarnessManifest
    config: dict
    config_sources: dict

    def run(self, task: str, *, workdir: Path, output: Path, smoke: bool = False,
            model_name: str | None = None, executor: Executor | None = None,
            step_limit: int | None = None) -> tuple[dict, dict]:
        """Return (exit info, native chat trajectory) and save the trajectory to output."""
        ...

    def resolve_model_config(self, model_name: str | None = None) -> dict: ...
    def resolve_cost_tracking(self, base_url: str | None) -> str: ...
    def resolve_request_config(self) -> dict: ...
    def discover_tools(self, *, smoke: bool = False) -> list[dict[str, Any]]: ...
