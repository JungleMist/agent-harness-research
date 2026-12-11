"""Score an atomic edit against a private reference using workbook semantics."""
from copy import copy
import json
import re
from pathlib import Path
from xml.etree.ElementTree import tostring

from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.utils.cell import range_boundaries


def apply(book, spec):
    sheet = book[spec["sheet"]]
    left, top, right, bottom = range_boundaries(spec["range"])
    changes = 0
    for row in sheet.iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right):
        for cell in row:
            op, value = spec["operation"], spec["value"]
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


def styles(cell):
    fill = cell.fill
    if getattr(fill, "patternType", None) == "solid" and fill.fgColor.type == "rgb":
        # Excel cell fills ignore alpha and the background color of solid fills.
        fill_key = ("solid", fill.fgColor.rgb[-6:].upper())
    else:
        fill_key = tostring(fill.to_tree())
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


def measure(expected, actual, spec):
    """Partial-credit modification and non-target preservation for GEPA ranking."""
    left, top, right, bottom = range_boundaries(spec["range"])
    target = {(row, column) for row in range(top, bottom + 1)
              for column in range(left, right + 1)}
    sheet = spec["sheet"]
    view = actual[sheet] if sheet in actual.sheetnames else None
    hits = sum(1 for row, column in target if view is not None and target_matches(
        view.cell(row, column), spec["operation"], spec["value"]))
    modification = hits / len(target)
    preserved = total = 0
    for name in expected.sheetnames:
        other = actual[name] if name in actual.sheetnames else None
        source = expected[name]
        keys = set(source._cells) | (set(other._cells) if other is not None else set())
        for key in keys:
            if name == sheet and key in target:
                continue
            total += 1
            if other is not None and cell_state(source.cell(*key)) == cell_state(other.cell(*key)):
                preserved += 1
    return modification, preserved / total if total else 1.0


def main():
    log = Path("/logs/verifier")
    log.mkdir(parents=True, exist_ok=True)
    for name in ("reward.txt", "reward.json", "result.json"):
        (log / name).unlink(missing_ok=True)
    expected = load_workbook("/tests/expected.xlsx")
    spec = json.loads(Path("/tests/target.json").read_text())
    output = Path("/mnt/spreadsheet_output/output.xlsx")
    missing, invalid = not output.is_file(), False
    reward, modification, regression = 0, 0.0, 0.0
    if not missing:
        try:
            actual = load_workbook(output)
        except Exception:
            # Only candidate decoding is counted as a malformed submission.
            invalid = True
        else:
            if spec["operation"] == "percent" and spec["sheet"] in actual:
                left, top, right, bottom = range_boundaries(spec["range"])
                for row in actual[spec["sheet"]].iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right):
                    for cell in row:
                        if target_matches(cell, "percent", spec["value"]):
                            cell.number_format = expected[spec["sheet"]][cell.coordinate].number_format
            reward = int(equivalent(expected, actual))
            modification, regression = measure(expected, actual, spec)
            if reward:
                modification = regression = 1.0
    result = {"modification_accuracy": modification, "regression_accuracy": regression,
              "accuracy": float(reward), "missing_output": missing, "invalid_output": invalid,
              "comparison": "attributes"}
    (log / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (log / "reward.json").write_text(json.dumps(
        {"reward": reward, "modification_accuracy": modification, "regression_accuracy": regression}))


if __name__ == "__main__":
    main()
