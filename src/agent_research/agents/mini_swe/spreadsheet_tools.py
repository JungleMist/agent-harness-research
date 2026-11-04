"""mini translation of the neutral SpreadsheetBench tools (tools/spreadsheet.py)."""
from minisweagent.exceptions import FormatError

from agent_research.agents.mini_swe.environment import SpreadsheetEnvironment
from agent_research.tools.spreadsheet import (BASH_TOOL, RESOURCE_ROOT, SUBMIT_TOOL, TOOLS, VIEW_TOOL, ParseError,
                                              parse_actions as _parse_actions)

__all__ = ["BASH_TOOL", "VIEW_TOOL", "SUBMIT_TOOL", "TOOLS", "RESOURCE_ROOT", "parse_actions", "SpreadsheetEnvironment"]


def parse_actions(response, format_error_template: str | None = None, *, tools=None) -> list[dict]:
    try:
        return _parse_actions(response, format_error_template, tools=tools)
    except ParseError as error:
        raise FormatError({"role": "user", "content": str(error),
                           "extra": {"interrupt_type": "FormatError"}}) from None
