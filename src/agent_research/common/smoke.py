"""Deterministic engineering-smoke scripts shared by all harnesses; never model results."""
import ast
import json
from pathlib import Path
import re
import shlex

SMOKE_TASK = "Create smoke.txt containing exactly harbor-mini-ok followed by a newline."
SMOKE_COMMANDS = (
    "printf 'harbor-mini-ok\\n' > smoke.txt",
    "cat smoke.txt",
    "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nharbor-mini-ok\\n'",
)
SMOKE_SUMMARY = "Engineering smoke memory: input was inspected; retain the workbook paths and verify the output."


def bash_smoke_commands(task):
    """Exercise the submission interface of the two workbook ports offline."""
    if ("python solve.py INPUT.xlsx OUTPUT.xlsx" in task
            and "/mnt/spreadsheet_output/solve.py" in task):
        script = "import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\n"
        return ("ls -l /mnt/spreadsheet_data/input.xlsx",
                "printf %s " + shlex.quote(script) + " > /mnt/spreadsheet_output/solve.py",
                "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'")
    if ("Input workbook: `/mnt/spreadsheet_data/input.xlsx`." in task
            and "Save the completed workbook to `/mnt/spreadsheet_output/output.xlsx`." in task):
        return ("ls -l /mnt/spreadsheet_data/input.xlsx",
                "cp /mnt/spreadsheet_data/input.xlsx /mnt/spreadsheet_output/output.xlsx",
                "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'")
    return None


def spreadsheet_smoke_calls(task_context: dict, tools: str):
    source, output = task_context["spreadsheet_path"], task_context["output_path"]
    parent = shlex.quote(str(Path(output).parent))
    if tools == "bash_only":
        return iter([
            ("bash", {"command": "python3 -c " + shlex.quote("import openpyxl; w=openpyxl.load_workbook(" + repr(source) + "); print(w.sheetnames)")}),
            ("bash", {"command": "mkdir -p " + parent + " && cp " + shlex.quote(source) + " " + shlex.quote(output)}),
            ("bash", {"command": "test -s " + shlex.quote(output) + " && printf 'Output exists\\n'"}),
            ("bash", {"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"}),
        ])
    return iter([
        ("view_xlsx", {"file_path": source, "mode": "list"}),
        ("view_xlsx", {"file_path": source, "mode": "content", "start_row": 1, "end_row": 5}),
        ("bash", {"command": "ls -l " + shlex.quote(source)}),
        ("bash", {"command": "mkdir -p " + parent + " && cp " + shlex.quote(source) + " " + shlex.quote(output)}),
        ("bash", {"command": "test -s " + shlex.quote(output) + " && printf 'Output exists\\n'"}),
        ("submit", {}),
    ])


def resolve_smoke_call(name: str, args: dict, messages: list[dict]) -> dict:
    """The source positional CLI cannot represent a missing sheet before row bounds.

    Use the actual first sheet from list output, never guess a workbook sheet name.
    """
    if name != "view_xlsx" or args.get("mode") != "content":
        return args
    sheet = None
    for item in reversed(messages):
        if item.get("role") != "tool":
            continue
        match = re.search(r"Sheets: (\[[^\n]*\])", str(item.get("content", "")))
        if match:
            try:
                names = ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                break
            if isinstance(names, list) and names and isinstance(names[0], str):
                sheet = names[0]
            break
    return dict(args, sheet=sheet) if sheet is not None else {
        key: value for key, value in args.items() if key not in {"start_row", "end_row"}}


def scripted_response(model_name: str, *, call=None, call_id=None, content="", summary=False):
    from litellm import ModelResponse
    if summary:
        message = {"role": "assistant", "content": content}
    else:
        name, args = call
        message = {"role": "assistant", "content": content, "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    return ModelResponse(model=model_name, choices=[{"index": 0, "finish_reason": "stop" if summary else "tool_calls",
                                                     "message": message}],
                         usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
