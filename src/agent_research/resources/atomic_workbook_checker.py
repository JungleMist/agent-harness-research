"""Independent atomic-workbook checker using only instruction, input, and output.

No expected workbook, target.json, verifier result, task-ID lookup, or style/binary
identity is consulted. The parser is intentionally conservative: unsupported or
ambiguous instructions return ``undecidable`` and leave the original output alone.
"""

from copy import copy
import json
from pathlib import Path
import re
from xml.etree.ElementTree import tostring

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import range_boundaries


def _fill_key(fill):
    if getattr(fill, "patternType", None) == "solid" and fill.fgColor.type == "rgb":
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


def cell_state(cell):
    return (cell.value, cell.data_type, styles(cell))


def target_matches(cell, operation, value):
    if operation == "fill":
        fill = cell.fill
        return (fill.patternType == "solid" and fill.fgColor.type == "rgb"
                and fill.fgColor.rgb[-6:].upper() == value[-6:].upper())
    if operation in ("bold", "italic"):
        return bool(getattr(cell.font, operation)) == value
    current = getattr(cell.alignment, operation)
    return (bool(current) if operation == "wrapText" else current) == value


def inspect_target_preservation(ref_cell, actual_cell, ops_on_cell):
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


COLORS = {
    "yellow": "FFFF00",
    "green": "008000",
    "white": "FFFFFF",
    "red": "FF0000",
    "blue": "0000FF",
}
CELL_RANGE = re.compile(
    r"(?<![#A-Za-z0-9_])\$?([A-Z]{1,3})\$?([1-9]\d*)"
    r"(?:\s*(?::|-|to)\s*\$?(?:([A-Z]{1,3})\$?)?([1-9]\d*))?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class AmbiguousInstruction(ValueError):
    pass


def _sheet_from_text(text, range_match, sheetnames):
    prefix = text[:range_match.start()]
    suffix = text[range_match.end():].strip().rstrip(". ")
    suffix = re.split(r"\bwhile\s+(?:preserving|keeping)\b", suffix, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    suffix = re.split(r"\bwith\s+solid\b", suffix, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    explicit = re.match(r"^On sheet\s+(.+?),\s*(?:make|set|apply)\b", text, re.IGNORECASE)
    if explicit:
        candidate = explicit.group(1).strip()
    else:
        location = re.search(r"\b(?:on|in|of)\s+(.+?)\s*$", suffix, re.IGNORECASE)
        if not location:
            raise AmbiguousInstruction("Cannot locate a sheet after the target range")
        candidate = location.group(1).strip()
        candidate = re.sub(r"^sheet\s+", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s+sheet$", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"^cell\s+(?:on|in|of)\s+", "", candidate, flags=re.IGNORECASE)
    aliases = [candidate]
    if candidate.isdigit():
        aliases.append(f"sheet{candidate}")
    matches = [name for name in sheetnames if any(name.casefold() == alias.casefold() for alias in aliases)]
    if len(matches) != 1:
        raise AmbiguousInstruction(f"Sheet {candidate!r} is absent or ambiguous")
    return matches[0]


def parse_instruction(instruction, sheetnames):
    """Parse the supported task-visible atomic style grammar into edit specs."""
    text = instruction.split("Input workbook:", 1)[0].strip()
    if not text:
        raise AmbiguousInstruction("Empty instruction")
    matches = list(CELL_RANGE.finditer(text))
    if len(matches) != 1:
        raise AmbiguousInstruction(f"Expected one target range, found {len(matches)}")
    match = matches[0]
    first_col, first_row, second_col, second_row = match.groups()
    second_col = second_col or first_col
    if second_row is None:
        target_range = f"{first_col.upper()}{first_row}"
    else:
        target_range = (
            f"{first_col.upper()}{first_row}:{second_col.upper()}{second_row}"
        )
    # Canonicalize reversed and single-cell ranges using openpyxl's own parser.
    left, top, right, bottom = range_boundaries(target_range)
    target_range = f"{get_column_letter(left)}{top}:{get_column_letter(right)}{bottom}"
    sheet = _sheet_from_text(text, match, sheetnames)

    action = re.split(r"\bwhile\s+(?:preserving|keeping)\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    edits = []

    def add(operation, value):
        edit = {"sheet": sheet, "range": target_range, "operation": operation, "value": value}
        if edit not in edits:
            edits.append(edit)

    if re.search(r"\bunwrap\b", action, re.IGNORECASE):
        add("wrapText", False)
    elif re.search(r"\bwrap(?:\s*text)?\b", action, re.IGNORECASE):
        add("wrapText", True)

    for operation in ("bold", "italic"):
        found = re.search(rf"\b{operation}\b(?:\s*\(?(true|false)\)?)?", action, re.IGNORECASE)
        if found:
            add(operation, (found.group(1) or "true").casefold() == "true")

    horizontal = re.search(
        r"\bhorizontal\s+alignment\s+(left|center|right|justify|distributed)\b",
        action,
        re.IGNORECASE,
    ) or re.search(
        r"\b(left|center|right|justify|distributed)\s+horizontal\s+alignment\b",
        action,
        re.IGNORECASE,
    )
    if horizontal:
        add("horizontal", horizontal.group(1).casefold())

    color = re.search(r"#([0-9A-Fa-f]{6})", action)
    color_value = color.group(1).upper() if color else None
    if color_value is None:
        named = re.search(
            r"\b(?:fill\s+color\s+(?:to\s+)?|apply\s+|solid\s+)(yellow|green|white|red|blue)\b",
            action,
            re.IGNORECASE,
        )
        if named:
            color_value = COLORS[named.group(1).casefold()]
    if color_value is not None:
        if re.search(r"font\s+(?:color|colour)", action, re.IGNORECASE):
            raise AmbiguousInstruction("Font color edits are outside this checker's grammar")
        add("fill", color_value)

    if not edits:
        raise AmbiguousInstruction("No supported target operation found")
    return {"edits": edits}


def _difference(value):
    if isinstance(value, dict):
        return {str(key): _difference(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_difference(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _issue(issue_type, sheet, cell, attribute, expected, observed):
    return {
        "type": issue_type,
        "sheet": sheet,
        "cell": cell,
        "attribute": attribute,
        "expected": _difference(expected),
        "observed": _difference(observed),
    }


def _semantic_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "to_tree"):
        return tostring(value.to_tree())
    return str(value)


def _preservation_difference(before, after, operations, attribute):
    if attribute == "value":
        return before.value, after.value
    if attribute == "font_other_attributes":
        expected, observed = {}, {}
        for name in ("name", "sz", "color", "u", "strike", "vertAlign", "outline", "shadow", "charset", "family", "scheme"):
            left, right = _semantic_value(getattr(before.font, name, None)), _semantic_value(getattr(after.font, name, None))
            if left != right:
                expected[name], observed[name] = left, right
        return (expected or {"normalized_xml": tostring(before.font.to_tree())},
                observed or {"normalized_xml": tostring(after.font.to_tree())})
    if attribute == "fill":
        return _fill_key(before.fill), _fill_key(after.fill)
    if attribute == "alignment_other_attributes":
        expected, observed = {}, {}
        for name in ("horizontal", "vertical", "wrapText", "shrinkToFit", "indent", "textRotation", "relativeIndent", "justifyLastLine", "readingOrder"):
            if name in operations:
                continue
            left = getattr(before.alignment, name, None)
            right = getattr(after.alignment, name, None)
            if name == "wrapText":
                left = None if left is False else left
                right = None if right is False else right
            if left != right:
                expected[name], observed[name] = left, right
        return (expected or {"normalized_xml": tostring(before.alignment.to_tree())},
                observed or {"normalized_xml": tostring(after.alignment.to_tree())})
    if attribute == "border":
        return tostring(before.border.to_tree()), tostring(after.border.to_tree())
    if attribute == "protection":
        return tostring(before.protection.to_tree()), tostring(after.protection.to_tree())
    if attribute == "number_format":
        keys = ("number_format", "quotePrefix", "pivotButton")
        return ({key: getattr(before, key) for key in keys}, {key: getattr(after, key) for key in keys})
    return "preserve original value", "changed"


def _structure_issues(source, actual):
    issues = []
    if source.sheetnames != actual.sheetnames:
        return [_issue("workbook_structure_changed", "", "", "sheetnames", source.sheetnames, actual.sheetnames)]
    for name in source.sheetnames:
        a, b = source[name], actual[name]
        for attribute, left, right in (
            ("sheet_state", a.sheet_state, b.sheet_state),
            ("merged_cells", sorted(map(str, a.merged_cells.ranges)), sorted(map(str, b.merged_cells.ranges))),
            ("conditional_formatting", a.conditional_formatting._cf_rules, b.conditional_formatting._cf_rules),
            ("data_validations", a.data_validations, b.data_validations),
            ("sheet_format", a.sheet_format, b.sheet_format),
            ("table_names", sorted(a.tables), sorted(b.tables)),
            ("tables", [a.tables[name] for name in sorted(a.tables)], [b.tables[name] for name in sorted(b.tables)] if set(a.tables) == set(b.tables) else []),
        ):
            if left != right:
                issues.append(_issue("workbook_structure_changed", name, "", attribute, left, right))
    return issues


def check_workbook(instruction, input_path, output_path):
    """Check a saved workbook and return structured, model-safe feedback."""
    input_path, output_path = Path(input_path), Path(output_path)
    base = {
        "schema_version": "atomic-task-visible-check-v1",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "issues": [],
        "feedback": None,
    }
    if not output_path.is_file():
        return base | {"status": "missing_output", "decidable": False, "should_repair": False}
    try:
        source = load_workbook(input_path, data_only=False)
        actual = load_workbook(output_path, data_only=False)
    except Exception as exc:
        return base | {
            "status": "invalid_output",
            "decidable": False,
            "should_repair": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        spec = parse_instruction(instruction, source.sheetnames)
    except AmbiguousInstruction as exc:
        return base | {
            "status": "undecidable",
            "decidable": False,
            "should_repair": False,
            "error": str(exc),
        }

    issues = _structure_issues(source, actual)
    targets = {}
    for edit in spec["edits"]:
        left, top, right, bottom = range_boundaries(edit["range"])
        sheet = actual[edit["sheet"]]
        for row in range(top, bottom + 1):
            for column in range(left, right + 1):
                key = (edit["sheet"], row, column)
                targets.setdefault(key, set()).add(edit["operation"])
                cell = sheet.cell(row, column)
                if not target_matches(cell, edit["operation"], edit["value"]):
                    coordinate = f"{get_column_letter(column)}{row}"
                    if edit["operation"] == "fill":
                        observed = {
                            "patternType": cell.fill.patternType,
                            "fgColor_type": cell.fill.fgColor.type,
                            "fgColor": cell.fill.fgColor.rgb,
                        }
                        expected = {"patternType": "solid", "fgColor": edit["value"]}
                    elif edit["operation"] in ("bold", "italic"):
                        observed = bool(getattr(cell.font, edit["operation"]))
                        expected = edit["value"]
                    else:
                        observed = getattr(cell.alignment, edit["operation"])
                        expected = edit["value"]
                        if edit["operation"] == "wrapText":
                            observed = bool(observed)
                    issues.append(_issue(
                        "target_not_completed", edit["sheet"], coordinate,
                        edit["operation"], expected, observed,
                    ))

    for (sheet_name, row, column), operations in sorted(targets.items()):
        before = source[sheet_name].cell(row, column)
        after = actual[sheet_name].cell(row, column)
        preserved, lost = inspect_target_preservation(before, after, operations)
        if not preserved:
            for attribute in lost:
                expected, observed = _preservation_difference(before, after, operations, attribute)
                issues.append(_issue(
                    "target_non_target_attribute_changed", sheet_name,
                    f"{get_column_letter(column)}{row}", attribute, expected, observed,
                ))

    for sheet_name in source.sheetnames:
        before_sheet, after_sheet = source[sheet_name], actual[sheet_name]
        sheet_targets = {(row, column) for name, row, column in targets if name == sheet_name}
        for key in sorted(set(before_sheet._cells) | set(after_sheet._cells)):
            if key in sheet_targets:
                continue
            before = before_sheet.cell(*key)
            after = after_sheet.cell(*key)
            coordinate = f"{get_column_letter(key[1])}{key[0]}"
            if (before.value, before.data_type) != (after.value, after.data_type):
                issues.append(_issue(
                    "non_target_region_changed", sheet_name, coordinate,
                    "formula" if before.data_type == "f" else "value",
                    before.value, after.value,
                ))
            if cell_state(before)[1] != cell_state(after)[1]:
                issues.append(_issue(
                    "non_target_region_changed", sheet_name, coordinate,
                    "style_or_protection", "preserve original semantics", "changed",
                ))

    # Keep feedback bounded and deterministic while retaining all issue records.
    status = "fail" if issues else "pass"
    feedback = None
    if issues:
        feedback = {
            "message": "Issue exactly one bash tool action that repairs only the listed differences, preserves every other semantic attribute, and saves the repaired workbook to output_path. Do not call submit: deterministic recheck and finalization follow this bash action.",
            "output_path": str(output_path),
            "operations": spec["edits"],
            "issues": issues[:40],
            "omitted_issue_count": max(0, len(issues) - 40),
        }
    return base | {
        "status": status,
        "decidable": True,
        "should_repair": bool(issues),
        "issues": issues,
        "parsed_target": spec,
        "issue_counts": {
            kind: sum(issue["type"] == kind for issue in issues)
            for kind in sorted({issue["type"] for issue in issues})
        },
        "feedback": feedback,
    }


def write_check(report_path, instruction, input_path, output_path):
    report = check_workbook(instruction, input_path, output_path)
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction-file", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    report = write_check(
        args.report, args.instruction_file.read_text(), args.input, args.output,
    )
    print(json.dumps({
        "status": report["status"],
        "decidable": report["decidable"],
        "should_repair": report["should_repair"],
        "issue_counts": report.get("issue_counts", {}),
        "feedback": report.get("feedback"),
        "error": report.get("error"),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
