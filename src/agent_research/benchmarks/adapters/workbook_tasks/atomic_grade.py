"""Score an atomic edit against a private reference using workbook semantics."""
from copy import copy
import json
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
            elif op in ("bold", "italic"):
                if bool(getattr(cell.font, op)) == value:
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


def main():
    expected = load_workbook("/tests/expected.xlsx")
    try:
        actual = load_workbook("/mnt/spreadsheet_output/output.xlsx")
    except Exception:
        # Only candidate decoding is counted as a malformed submission.
        correct = False
    else:
        correct = equivalent(expected, actual)
    Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": int(correct)}))


if __name__ == "__main__":
    main()
