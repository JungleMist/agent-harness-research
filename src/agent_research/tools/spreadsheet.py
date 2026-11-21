"""SpreadsheetBench function tools, observations and helper installation; harness neutral."""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex
import uuid


from agent_research.common.execution import ExecutionEnvironment
from agent_research.optimizations.base import ModuleManifest
from agent_research.tools.function_calls import parse_function_call

NAME = "ssb-tools"
def validate_options(options: dict) -> None:
    if set(options) != {"name"}:
        raise ValueError("ssb-tools takes no options")


MANIFEST = ModuleManifest(
    name=NAME,
    requires=frozenset({"transport.request", "parser.actions", "execution.middleware", "termination.stop"}),
    layer="semantic",
    validate_options=validate_options,
    sources=("src/agent_research/tools/spreadsheet.py", "src/agent_research/tools/function_calls.py",
             "src/agent_research/resources/spreadsheetbench_swe/view_xlsx.py"),
)

RESOURCE_ROOT = Path(__file__).resolve().parents[1] / "resources/spreadsheetbench_swe"

# Descriptions and argument order match SWE-agent tools/commands.py and bundle config.yaml.
VIEW_TOOL = {"type": "function", "function": {"name": "view_xlsx", "description": "view the content of an xlsx file. Can list all sheets or view a specific sheet's contents with optional row range",
    "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string", "description": "the path to the xlsx file to view"},
        "mode": {"type": "string", "description": "mode to use: 'list' to list all sheet names, 'content' to view sheet contents (default: content)"},
        "sheet": {"type": "string", "description": "sheet name to view (if not provided, views the first visible sheet)"},
        "start_row": {"type": "integer", "description": "starting row number to view (1-based index, if not provided, starts from the first row with data)"},
        "end_row": {"type": "integer", "description": "ending row number to view (1-based index, if not provided, views until the last row with data)"}}, "required": ["file_path"]}}}
SUBMIT_TOOL = {"type": "function", "function": {"name": "submit", "description": "submits the current file",
    "parameters": {"type": "object", "properties": {}, "required": []}}}
# Preserve the source tool order following the harness's own Bash tool.
SSB_TOOLS = [SUBMIT_TOOL, VIEW_TOOL]


def tool_schemas(bash_tool: dict) -> list[dict]:
    return deepcopy([bash_tool, *SSB_TOOLS])


def parse_actions(response, format_error_template: str | None = None, *, tools) -> list[dict]:
    call_id, name, args = parse_function_call(response, tools, format_error_template)
    schema = next(t["function"]["parameters"] for t in tools if t["function"]["name"] == name)
    if name == "bash":
        command = args["command"]
    elif name == "submit":
        command = "submit"
    else:
        command = shlex.join(["view_xlsx"] + [str(args[key]) for key in schema["properties"] if key in args])
    return [{"command": command, "tool_call_id": call_id, "tool": name, "arguments": args}]


class SpreadsheetExecution(ExecutionEnvironment):
    """Install licensed helpers inside the execution environment, then delegate all calls.

    The helper path is unique per trial; there is no global install, pip call or run lock.
    submit prints the completion marker, keeping the successful-return/first-output-line rule.
    """
    def __init__(self, environment, **kwargs):
        super().__init__(environment, **kwargs)
        self.directory = "/tmp/agent-research-tools-" + uuid.uuid4().hex
        self.installed = False

    def _install(self):
        if self.installed:
            return
        source = (RESOURCE_ROOT / "view_xlsx.py").read_text()
        files = {"view_xlsx": source, "submit": "#!/bin/sh\nprintf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'\n"}
        payload = base64.b64encode(json.dumps(files).encode()).decode()
        program = ("import base64,json,pathlib; p=pathlib.Path(" + repr(self.directory) + "); p.mkdir(); "
                   "files=json.loads(base64.b64decode(" + repr(payload) + ")); "
                   "[(p.joinpath(name).write_text(text),p.joinpath(name).chmod(0o700)) for name,text in files.items()]")
        result = self.environment.execute({"command": shlex.join(["python3", "-c", program])})
        if result.get("returncode") != 0:
            raise RuntimeError("Cannot install baseline tools in the task environment: " + result.get("output", ""))
        self.installed = True

    def execute(self, action, cwd="", *, timeout=None):
        self._install()
        command = action.get("command", "")
        prefix = "export PATH=" + shlex.quote(self.directory) + ":\"$PATH\"; "
        wrapped = dict(action, command=prefix + "export PIP_PROGRESS_BAR=off; " + command)
        return super().execute(wrapped, cwd=cwd, timeout=timeout)

    def serialize(self):
        result = super().serialize()
        result.setdefault("info", {}).setdefault(NAME, {}).update({"tool_directory": self.directory,
            "viewer_sha256": hashlib.sha256((RESOURCE_ROOT / "view_xlsx.py").read_bytes()).hexdigest()})
        return result
