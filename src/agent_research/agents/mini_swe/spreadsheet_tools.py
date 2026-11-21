"""mini translation of the neutral SpreadsheetBench tools (tools/spreadsheet.py)."""
from minisweagent.exceptions import FormatError

from agent_research.agents.mini_swe.environment import UpstreamStops

from agent_research.tools.function_calls import ParseError
from agent_research.tools.spreadsheet import SpreadsheetExecution, parse_actions as _parse_actions


def parse_actions(response, format_error_template: str | None = None, *, tools) -> list[dict]:
    try:
        return _parse_actions(response, format_error_template, tools=tools)
    except ParseError as error:
        raise FormatError({"role": "user", "content": str(error),
                           "extra": {"interrupt_type": "FormatError"}}) from None


class SpreadsheetEnvironment(UpstreamStops, SpreadsheetExecution):
    pass
