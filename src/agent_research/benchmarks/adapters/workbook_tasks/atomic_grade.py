"""Score an atomic edit against a private reference using workbook semantics."""
from copy import copy
import json
import re
from pathlib import Path
from xml.etree.ElementTree import tostring

from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.utils.cell import range_boundaries


def normalize_edits(spec):
    """Return a normalized list of edit dicts from a single-edit or multi-edit spec."""
    if "edits" in spec:
        return list(spec["edits"])
    return [spec]


def apply(book, spec):
    changes = 0
    for edit in normalize_edits(spec):
        sheet = book[edit["sheet"]]
        left, top, right, bottom = range_boundaries(edit["range"])
        op, value = edit["operation"], edit["value"]
        for row in sheet.iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right):
            for cell in row:
                if op == "fill":
                    color = cell.fill.fgColor
                    if cell.fill.patternType == "solid" and color.type == "rgb" and color.rgb[-6:].upper() == value[-6:]:
                        continue
                    cell.fill = PatternFill(patternType="solid", fgColor=value)
                elif op == "percent":
                    if target_matches(cell, op, value):
                        continue
                    cell.number_format = value
                elif op in ("value", "formula"):
                    if cell.value == value and type(cell.value) is type(value):
                        continue
                    cell.value = value
                elif op in ("sz", "u", "bold", "italic"):
                    if target_matches(cell, op, value):
                        continue
                    font = copy(cell.font)
                    setattr(font, op, value)
                    cell.font = font
                else:
                    current = getattr(cell.alignment, op)
                    if (bool(current) if op == "wrapText" else current) == value:
                        continue
                    alignment = copy(cell.alignment)
                    setattr(alignment, op, value)
                    cell.alignment = alignment
                changes += 1
    return changes


def _fill_key(fill):
    if getattr(fill, "patternType", None) == "solid" and fill.fgColor.type == "rgb":
        # Excel cell fills ignore alpha and the background color of solid fills.
        return ("solid", fill.fgColor.rgb[-6:].upper())
    return tostring(fill.to_tree())


def styles(cell):
    fill_key = _fill_key(cell.fill)
    alignment = copy(cell.alignment)
    if alignment.wrapText is False:
        alignment.wrapText = None
    return (tostring(cell.font.to_tree()), fill_key, tostring(cell.border.to_tree()),
            tostring(alignment.to_tree()), tostring(cell.protection.to_tree()),
            cell.number_format, cell.quotePrefix, cell.pivotButton)


def equivalent(expected, actual):
    if expected.sheetnames != actual.sheetnames:
        return False
    style_caches = ({}, {})

    def cell_style(cell, cache):
        key = cell.style_id
        if key not in cache:
            cache[key] = styles(cell)
        return cache[key]

    for ws in expected:
        other = actual[ws.title]
        if ws.sheet_state != other.sheet_state or ws.merged_cells != other.merged_cells:
            return False
        if (ws.conditional_formatting._cf_rules != other.conditional_formatting._cf_rules
                or ws.data_validations != other.data_validations
                or ws.sheet_format != other.sheet_format
                or set(ws.tables) != set(other.tables)
                or any(ws.tables[name] != other.tables[name] for name in ws.tables)):
            return False
        for key in ("row_dimensions", "column_dimensions"):
            a, b = getattr(ws, key), getattr(other, key)
            if set(a) != set(b) or any(dict(a[k]) != dict(b[k]) or styles(a[k]) != styles(b[k]) for k in a):
                return False
        for key in ws._cells.keys() | other._cells.keys():
            a, b = ws.cell(*key), other.cell(*key)
            if (a.value, a.data_type) != (b.value, b.data_type) or cell_style(a, style_caches[0]) != cell_style(b, style_caches[1]):
                return False
    return True


def target_matches(cell, operation, value):
    if operation == "fill":
        fill = cell.fill
        return (fill.patternType == "solid" and fill.fgColor.type == "rgb"
                and fill.fgColor.rgb[-6:].upper() == value[-6:].upper())
    if operation == "percent":
        return bool(re.fullmatch(r"0(?:\.0+)?%", cell.number_format))
    if operation == "value":
        return cell.value == value and type(cell.value) is type(value)
    if operation in ("sz", "u"):
        return getattr(cell.font, operation) == value
    if operation in ("bold", "italic"):
        return bool(getattr(cell.font, operation)) == value
    current = getattr(cell.alignment, operation)
    return (bool(current) if operation == "wrapText" else current) == value


def cell_state(cell):
    return (cell.value, cell.data_type, styles(cell))


def inspect_target_preservation(ref_cell, actual_cell, ops_on_cell):
    """Check whether non-target attributes and value on a target cell match ref_cell."""
    ops = set(ops_on_cell)
    lost = []
    if (ref_cell.value, ref_cell.data_type) != (actual_cell.value, actual_cell.data_type):
        lost.append("value")

    ref_font = copy(ref_cell.font)
    act_font = copy(actual_cell.font)
    for op in ("bold", "italic"):
        if op in ops:
            setattr(act_font, op, getattr(ref_font, op))
    if tostring(ref_font.to_tree()) != tostring(act_font.to_tree()):
        lost.append("font_other_attributes")

    if "fill" not in ops and _fill_key(ref_cell.fill) != _fill_key(actual_cell.fill):
        lost.append("fill")

    ref_align = copy(ref_cell.alignment)
    act_align = copy(actual_cell.alignment)
    if ref_align.wrapText is False:
        ref_align.wrapText = None
    if act_align.wrapText is False:
        act_align.wrapText = None
    for op in ("wrapText", "horizontal"):
        if op in ops:
            setattr(act_align, op, getattr(ref_align, op))
    if tostring(ref_align.to_tree()) != tostring(act_align.to_tree()):
        lost.append("alignment_other_attributes")

    if tostring(ref_cell.border.to_tree()) != tostring(actual_cell.border.to_tree()):
        lost.append("border")
    if tostring(ref_cell.protection.to_tree()) != tostring(actual_cell.protection.to_tree()):
        lost.append("protection")
    if (ref_cell.number_format, ref_cell.quotePrefix, ref_cell.pivotButton) != (
        actual_cell.number_format, actual_cell.quotePrefix, actual_cell.pivotButton
    ):
        lost.append("number_format")

    return (len(lost) == 0), tuple(lost)


def measure_detailed(ref_book, actual, spec):
    """Compute modification, non-target regression, and target-cell non-target preservation."""
    edits = normalize_edits(spec)
    target_by_sheet = {}
    ops_by_cell = {}
    hits = 0
    total_checks = 0
    for edit in edits:
        left, top, right, bottom = range_boundaries(edit["range"])
        sheet = edit["sheet"]
        view = actual[sheet] if sheet in actual.sheetnames else None
        target_set = target_by_sheet.setdefault(sheet, set())
        for row in range(top, bottom + 1):
            for column in range(left, right + 1):
                total_checks += 1
                target_set.add((row, column))
                ops_by_cell.setdefault((sheet, row, column), set()).add(edit["operation"])
                if view is not None and target_matches(
                    view.cell(row, column), edit["operation"], edit["value"]
                ):
                    hits += 1
    modification = hits / total_checks if total_checks else 1.0

    preserved = total = 0
    for name in ref_book.sheetnames:
        other = actual[name] if name in actual.sheetnames else None
        source = ref_book[name]
        sheet_targets = target_by_sheet.get(name, set())
        keys = set(source._cells) | (set(other._cells) if other is not None else set())
        for key in keys:
            if key in sheet_targets:
                continue
            total += 1
            if other is not None and cell_state(source.cell(*key)) == cell_state(other.cell(*key)):
                preserved += 1
    regression = preserved / total if total else 1.0

    target_preserved = 0
    lost_categories = set()
    for (sheet, row, column), ops in ops_by_cell.items():
        if sheet not in actual.sheetnames or sheet not in ref_book.sheetnames:
            lost_categories.add("missing_sheet")
            continue
        ok, lost = inspect_target_preservation(
            ref_book[sheet].cell(row, column), actual[sheet].cell(row, column), ops
        )
        if ok:
            target_preserved += 1
        else:
            lost_categories.update(lost)
    target_preservation = target_preserved / len(ops_by_cell) if ops_by_cell else 1.0

    return {
        "modification_accuracy": modification,
        "regression_accuracy": regression,
        "target_style_preservation": target_preservation,
        "lost_target_attributes": sorted(lost_categories),
    }


def measure(expected, actual, spec):
    """Partial-credit modification and non-target preservation for GEPA ranking."""
    details = measure_detailed(expected, actual, spec)
    return details["modification_accuracy"], details["regression_accuracy"]


def main():
    log = Path("/logs/verifier")
    log.mkdir(parents=True, exist_ok=True)
    for name in ("reward.txt", "reward.json", "result.json"):
        (log / name).unlink(missing_ok=True)
    expected = load_workbook("/tests/expected.xlsx")
    spec = json.loads(Path("/tests/target.json").read_text())
    output = Path("/mnt/spreadsheet_output/output.xlsx")
    missing, invalid = not output.is_file(), False
    reward = 0
    modification = 0.0
    regression = 0.0
    target_preservation = 0.0
    lost_attrs = []
    outcome_category = "missing_output" if missing else "wrong_result"
    if not missing:
        try:
            actual = load_workbook(output)
        except Exception:
            # Only candidate decoding is counted as a malformed submission.
            invalid = True
            outcome_category = "invalid_output"
        else:
            if spec.get("operation") == "percent" and spec["sheet"] in actual:
                left, top, right, bottom = range_boundaries(spec["range"])
                for row in actual[spec["sheet"]].iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right):
                    for cell in row:
                        if target_matches(cell, "percent", spec["value"]):
                            cell.number_format = expected[spec["sheet"]][cell.coordinate].number_format
            reward = int(equivalent(expected, actual))
            details = measure_detailed(expected, actual, spec)
            modification = details["modification_accuracy"]
            regression = details["regression_accuracy"]
            target_preservation = details["target_style_preservation"]
            lost_attrs = details["lost_target_attributes"]
            if reward:
                modification = regression = target_preservation = 1.0
                lost_attrs = []
                outcome_category = "strict_pass"
    result = {
        "modification_accuracy": modification,
        "regression_accuracy": regression,
        "target_style_preservation": target_preservation,
        "lost_target_attributes": lost_attrs,
        "outcome_category": outcome_category,
        "accuracy": float(reward),
        "missing_output": missing,
        "invalid_output": invalid,
        "comparison": "attributes",
    }
    (log / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (log / "reward.json").write_text(json.dumps({
        "reward": reward,
        "modification_accuracy": modification,
        "regression_accuracy": regression,
        "target_style_preservation": target_preservation,
    }))


if __name__ == "__main__":
    main()
