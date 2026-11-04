"""SpreadsheetBench SWE-agent reproduction as one harness-neutral extension bundle.

Tools/parsing (tools/spreadsheet.py), LastNObservations + compaction
(context_management.py), shared call budget and the global timeout policy.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_research.optimizations.base import ModuleManifest
from agent_research.optimizations.context_management import ContextCompactionConfig

NAME = "spreadsheetbench_swe"


class SpreadsheetHarnessConfig(BaseModel):
    name: str = NAME
    tools: Literal["spreadsheet", "bash_only"] = "spreadsheet"
    last_n_observations: int = Field(default=3, gt=0)
    max_consecutive_execution_timeouts: Literal[3] = 3  # Global execution policy.
    context_compaction: ContextCompactionConfig = Field(default_factory=lambda: ContextCompactionConfig(enabled=True))
    model_config = ConfigDict(extra="forbid")


def _default_prompt(options: dict) -> str:
    # The bash-only control removes unavailable-tool introductions from the prompt.
    return "configs/prompts/mini_swe.yaml" if options.get("tools") == "bash_only" else "configs/prompts/spreadsheetbench_swe.yaml"


MANIFEST = ModuleManifest(
    name=NAME,
    requires=frozenset({"transport.request", "context.prepare", "budget.ledger", "parser.actions",
                        "observation.format", "execution.middleware", "termination.stop"}),
    layer="semantic",
    sources=("src/agent_research/optimizations/spreadsheetbench.py",
             "src/agent_research/optimizations/context_management.py",
             "src/agent_research/tools/function_calls.py",
             "src/agent_research/tools/spreadsheet.py",
             "src/agent_research/prompts/spreadsheetbench.py"),
    default_prompt=_default_prompt,
)
