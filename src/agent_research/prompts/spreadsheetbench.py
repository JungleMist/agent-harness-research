"""Inject only task-visible workbook paths and instructions; never read verifier data."""
import re


def task_context(task: str) -> dict[str, str]:
    input_match = re.search(r"^Input workbook: `([^`]+)`\.?$", task, re.MULTILINE)
    output_match = re.search(r"^Save the completed workbook to `([^`]+)`\.?$", task, re.MULTILINE)
    if not input_match or not output_match:
        raise ValueError("Spreadsheet baseline requires Harbor task text with 'Input workbook: `...`' "
                         "and 'Save the completed workbook to `...`' paths")
    return {"instruction": task[:input_match.start()].strip(),
            "spreadsheet_path": input_match.group(1), "output_path": output_match.group(1)}
