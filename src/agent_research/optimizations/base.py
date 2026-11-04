"""Module manifests for the optimization pool; contract types only, no harness imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from agent_research.agents.base import CAPABILITIES

# Extensions are listed outermost first: transport wraps semantic wraps execution.
LAYERS = ("transport", "semantic", "execution")


@dataclass(frozen=True)
class ModuleManifest:
    name: str
    requires: frozenset[str]
    layer: str
    sources: tuple[str, ...] = ()
    # Optional default prompt profile (repository-relative) for the module options.
    default_prompt: Callable[[dict], str | None] | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.layer not in LAYERS:
            raise ValueError(f"{self.name}: layer must be one of {LAYERS}")
        unknown = self.requires - CAPABILITIES
        if unknown:
            raise ValueError(f"{self.name}: unknown capabilities {sorted(unknown)}")
