"""Inject only task-visible workbook paths and instructions; never read verifier data."""
import re


def task_context(task: str) -> dict[str, str]:
    input_match = re.search(r"^Input workbook: `([^`]+)`\.?$", task, re.MULTILINE)
    output_match = re.search(r"^Save the completed workbook to `([^`]+)`\.?$", task, re.MULTILINE)
    if input_match and output_match:
        return {"instruction": task[:input_match.start()].strip(),
                "spreadsheet_path": input_match.group(1), "output_path": output_match.group(1)}
    # SpreadsheetBench v1 tasks ask for a reusable Python script instead of a workbook.
    input_match = re.search(r"^Inspect the example at (\S+)\.", task, re.MULTILINE)
    output_match = re.search(r"Save a reusable Python script to (\S+)\.", task, re.MULTILINE)
    if input_match and output_match:
        return {"instruction": task.strip(),
                "spreadsheet_path": input_match.group(1), "output_path": output_match.group(1)}
    raise ValueError("Spreadsheet baseline requires Harbor task text with either workbook paths "
                     "('Input workbook: `...`' / 'Save the completed workbook to `...`') or "
                     "script paths ('Inspect the example at ...' / 'Save a reusable Python script to ...')")
