"""Task-visible, reference-free diagnostics for GEPA reflection."""

from __future__ import annotations

from pathlib import Path
import re

CELL_RE = r"[A-Z]{1,3}[1-9][0-9]{0,6}"
AREA_RE = rf"{CELL_RE}(?::{CELL_RE})?"
OP_SIGNALS = {
    "bold": r"\bbold\b",
    "italic": r"\bitalic[s]?\b",
    "wrapText": r"\b(?:un)?wrap(?:ped)?\b",
    "horizontal": r"\b(?:align(?:ment|ed)?|center|centre|left|right|justify)\b",
    "fill": r"\b(?:fill|background|highlight|color|colour|shade)\b",
}


def _ensure_openpyxl():
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        from agent_research.benchmarks.adapters.workbook_tasks.common import workbook_library

        workbook_library()


def _submitted_workbook(trial_path: Path) -> Path | None:
    for pattern in ("jobs/*/*/artifacts/submission/output.xlsx", "jobs/*/*/artifacts/workbooks/*.xlsx"):
        found = sorted(trial_path.glob(pattern))
        if found:
            return found[0]
    return None


def _visible_prompt_body(instruction_text: str) -> str:
    lines = []
    for line in instruction_text.splitlines():
        if line.strip().startswith(("Input workbook:", "Save the completed workbook to")):
            continue
        lines.append(line)
    return "\n".join(lines)


def _visible_ranges(instruction_text: str) -> list[str]:
    body = _visible_prompt_body(instruction_text)
    normalized = re.sub(rf"(?<!\w)({CELL_RE})\s*(?:-|\bto\b)\s*({CELL_RE})(?!\w)", r"\1:\2", body)
    return list(dict.fromkeys(re.findall(rf"(?<![\w]){AREA_RE}(?![\w])", normalized)))


def _visible_operations(instruction_text: str) -> set[str]:
    words = _visible_prompt_body(instruction_text).lower()
    return {op for op, pattern in OP_SIGNALS.items() if re.search(pattern, words)}


def _visible_sheet(sheetnames: list[str], instruction_text: str, active_title: str | None) -> str | None:
    body = _visible_prompt_body(instruction_text)
    matches = []
    for name in sheetnames:
        pattern = re.escape(name)
        if numbered := re.fullmatch(r"sheet\s*(\d+)", name, re.I):
            pattern = r"sheet\s*" + numbered[1]
        if re.search(r"(?<!\w)" + pattern + r"(?!\w)", body, re.I):
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    return active_title if active_title in sheetnames else (sheetnames[0] if sheetnames else None)


def derive_task_visible_diagnostics(
    task_dir: Path, trial_path: Path, instruction_text: str, delivery: str
) -> tuple[str, ...]:
    """Compare task-visible input.xlsx and submitted output.xlsx without reading tests/."""
    if delivery == "missing":
        return ("missing_output_workbook",)
    if delivery == "invalid":
        return ("invalid_unreadable_workbook",)
    input_path = task_dir / "environment/input.xlsx"
    output_path = _submitted_workbook(trial_path)
    if not input_path.is_file() or output_path is None or not output_path.is_file():
        return ()

    _ensure_openpyxl()
    from openpyxl import load_workbook
    from openpyxl.utils.cell import range_boundaries
    from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (
        cell_state,
        equivalent,
        inspect_target_preservation,
    )

    try:
        input_wb = load_workbook(input_path)
        output_wb = load_workbook(output_path)
    except Exception:
        return ("invalid_unreadable_workbook",)

    tags: list[str] = []
    if input_wb.sheetnames != output_wb.sheetnames:
        tags.append("sheet_structure_modified")
    if equivalent(input_wb, output_wb):
        tags.append("output_identical_to_input")

    sheet = _visible_sheet(
        input_wb.sheetnames, instruction_text, input_wb.active.title if input_wb.active else None
    )
    ranges = _visible_ranges(instruction_text)
    ops = _visible_operations(instruction_text)
    if sheet and ranges and sheet in output_wb.sheetnames:
        target_coords: set[tuple[int, int]] = set()
        for area in ranges:
            try:
                left, top, right, bottom = range_boundaries(area)
            except ValueError:
                continue
            if (right - left + 1) * (bottom - top + 1) > 10000:
                continue
            for row in range(top, bottom + 1):
                for col in range(left, right + 1):
                    target_coords.add((row, col))

        in_ws = input_wb[sheet]
        out_ws = output_wb[sheet]
        lost_cats: set[str] = set()
        for row, col in sorted(target_coords):
            _, lost = inspect_target_preservation(in_ws.cell(row, col), out_ws.cell(row, col), ops)
            lost_cats.update(lost)
        if "font_other_attributes" in lost_cats:
            tags.append("target_font_other_attributes_overwritten")
        if "alignment_other_attributes" in lost_cats:
            tags.append("target_alignment_other_attributes_overwritten")
        if "value" in lost_cats:
            tags.append("target_value_or_formula_overwritten")
        if {"border", "protection", "number_format", "fill"} & lost_cats:
            tags.append("target_number_format_or_border_overwritten")

        non_target_changed = False
        for name in input_wb.sheetnames:
            if name not in output_wb.sheetnames:
                non_target_changed = True
                break
            src_ws, dst_ws = input_wb[name], output_wb[name]
            keys = set(src_ws._cells) | set(dst_ws._cells)
            for key in keys:
                if name == sheet and key in target_coords:
                    continue
                if cell_state(src_ws.cell(*key)) != cell_state(dst_ws.cell(*key)):
                    non_target_changed = True
                    break
            if non_target_changed:
                break
        if non_target_changed:
            tags.append("non_target_cells_modified")

    return tuple(dict.fromkeys(tags))
