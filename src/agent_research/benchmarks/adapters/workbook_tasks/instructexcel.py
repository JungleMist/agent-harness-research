"""Prepare the supported single-write subset of Microsoft's InstructExcel."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import warnings
from zipfile import ZipFile

from . import common

common.workbook_library()
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries
from .atomic_grade import apply, equivalent

NAME = "instructexcel-workbook-atomic"
CELL = r"[A-Z]{1,3}[1-9][0-9]{0,6}"
AREA = rf"{CELL}(?::{CELL})?"
COLORS = {"red": "FF0000", "yellow": "FFFF00", "green": "008000", "blue": "0000FF",
          "white": "FFFFFF", "black": "000000", "orange": "FFA500", "purple": "800080"}
OPS = {"getFont().setBold": "bold", "getFont().setItalic": "italic", "setWrapText": "wrapText",
       "setHorizontalAlignment": "horizontal", "getFill().setColor": "fill", "getFont().setSize": "sz", "getFont().setUnderline": "u"}


def candidate(record):
    # Whitelist the complete script. Upstream serializes // comments onto a single line.
    code = re.sub(r"//[^;{}]*?(?=\bselectedSheet\.getRange\()", "", record["output"])
    expr = (r'\s*function main\(workbook:\s*ExcelScript.Workbook\)\s*\{\s*'
            r'let selectedSheet\s*=\s*workbook\.getActiveWorksheet\(\);\s*'
            rf'selectedSheet\.getRange\("({AREA})"\)\.getFormat\(\)\.'
            + "(" + "|".join(map(re.escape, OPS)) + r')\(([^();]+)\);\s*\}\s*')
    percent = re.fullmatch(
        r'\s*function main\(workbook:\s*ExcelScript.Workbook\)\s*\{\s*let selectedSheet\s*=\s*workbook\.getActiveWorksheet\(\);\s*'
        rf'selectedSheet\.getRange\("({AREA})"\)\.setNumberFormatLocal\("(0(?:\.0+)?%)"\);\s*\}}\s*', code)
    if percent:
        area, fmt = percent.groups()
        words = record["input"]
        normalized = re.sub(rf"({CELL})\s*(?:-|\bto\b)\s*({CELL})", r"\1:\2", words)
        if (re.findall(rf"(?<!\w){AREA}(?!\w)", normalized) == [area]
                and re.search(r"\bpercent(?:age)?\b", words, re.I)
                and not re.search(r"decimal|precision|round|\d%|\band\b|\bthen\b", words, re.I)):
            return {"range": area, "operation": "percent", "value": fmt}
        raise ValueError("ambiguous_percent_instruction")
    direct = re.fullmatch(
        r'\s*function main\(workbook:\s*ExcelScript.Workbook\)\s*\{\s*let selectedSheet\s*=\s*workbook\.getActiveWorksheet\(\);\s*'
        rf'selectedSheet\.getRange\("({CELL})"\)\.setValue\(("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?)\);\s*\}}\s*', code)
    if direct:
        area, raw = direct.groups()
        value = json.loads(raw)
        instruction = record["input"].strip()
        if isinstance(value, str) and (not value or value.startswith("=")):
            raise ValueError("unsupported_value")
        # A literal and the destination must both be explicit in the instruction.
        if (re.findall(rf"(?<!\w){AREA}(?!\w)", instruction) == [area]
                and re.search(r"\b(?:write|insert|enter|set|put|type)\b", instruction, re.I)
                and re.search(r"(?<!\w)" + re.escape(str(value)) + r"(?!\w)", instruction)
                and not re.search(r"\b(?:and|then|also|formula|format)\b", instruction, re.I)):
            return {"range": area, "operation": "value", "value": value}
        raise ValueError("instruction_value_mismatch")
    match = re.fullmatch(expr, code)
    if not match:
        raise ValueError("unsupported_script")
    area, method, arg = match.groups()
    left, top, right, bottom = range_boundaries(area)
    if not (left <= right <= 16384 and top <= bottom <= 1048576 and (right-left+1)*(bottom-top+1) <= 100000):
        raise ValueError("unsupported_range")
    op = OPS[method]
    instruction = record["input"].strip()
    target_text = re.sub(rf"(?<!\w)({CELL})\s*(?:-|\bto\b)\s*({CELL})(?!\w)", r"\1:\2", instruction)
    targets = re.findall(rf"(?<![\w]){AREA}(?![\w])", target_text)
    if targets != [area]:
        raise ValueError("instruction_range_mismatch")
    words = instruction.lower()
    signals = {"bold": r"\bbold\b", "italic": r"\bitalic[s]?\b", "wrapText": r"\b(?:un)?wrap(?:ped)?\b",
               "horizontal": r"\b(?:align(?:ment|ed)?|center|centre)\b", "fill": r"\b(?:fill|background|highlight|color|colour)\b"}
    signals.update(sz=r"\bsize\b", u=r"\bunderline(?:d)?\b")
    if [key for key, pattern in signals.items() if re.search(pattern, words)] != [op] or re.search(
            r"\b(?:merge|delete|sort|border|conditional|insert|then|also|and apply)\b", words):
        raise ValueError("instruction_operation_mismatch")
    if op in ("bold", "italic", "wrapText"):
        value = arg == "true"
        negative = bool(re.search(r"\b(false|remove|unbold|unwrap|disable|off|not|no)\b", words))
        if arg not in ("true", "false") or value == negative:
            raise ValueError("instruction_value_mismatch")
    elif op == "sz":
        if not arg.isdigit() or not 1 <= int(arg) <= 409 or "font" not in words or not re.search(r"(?<!\w)" + arg + r"(?!\w)", words):
            raise ValueError("instruction_value_mismatch")
        value = int(arg)
    elif op == "u":
        value = "double" if "double" in words else "single"
        if arg != "ExcelScript.RangeUnderlineStyle." + value or re.search(r"\b(remove|false|off|not)\b", words):
            raise ValueError("instruction_value_mismatch")
    elif op == "horizontal":
        value = arg.removeprefix("ExcelScript.HorizontalAlignment.")
        if value not in ("left", "right", "center", "justify") or not re.search(rf"\b{value}\b", words):
            raise ValueError("instruction_value_mismatch")
    else:
        color = arg.strip('"').lower()
        value = COLORS.get(color, color.lstrip("#").upper())
        if not re.fullmatch("[0-9A-F]{6}", value) or not any(
                re.search(rf"\b{v}\b", words) for v in [value.lower(), *(k for k,c in COLORS.items() if c == value)]):
            raise ValueError("instruction_value_mismatch")
        value = "FF" + value
    return {"range": area, "operation": op, "value": value}


def cache_name(url):
    return hashlib.sha256(url.encode()).hexdigest() + ".xlsx"


def prepare(args, *, formulas=False):
    from .formula_tasks import formula_candidate, configure_formula
    dataset = "instructexcel-derived-formulas" if formulas else NAME
    source = args.dataset_root / "instruct_excel_benchmark.json"
    cache = args.workbook_cache or args.dataset_root / "workbooks"
    records = json.loads(source.read_text())
    with common.staging(args, dataset, cache) as root:
        rows, count = [], 0
        acquisition = cache / "acquisition.json"
        acquisition_errors = {}
        if acquisition.is_file():
            acquisition_errors = {r["url"]: r["error"] for r in json.loads(acquisition.read_text()) if "error" in r}
        hashes = {}
        shutil.copyfile(args.dataset_root / "LICENSE", root / "LICENSE.InstructExcel")
        for i, record in enumerate(records):
            key = f"ie-{i:05d}"
            url = record["metadata"]["filename"]
            row = {"id": key, "source_index": i, "url": url}
            rows.append(row)
            try:
                spec = formula_candidate(record) if formulas else candidate(record)
                left, top, right, bottom = range_boundaries(spec["range"])
                if not (left <= right <= 16384 and top <= bottom <= 1048576 and (right-left+1)*(bottom-top+1) <= 100000):
                    raise ValueError("unsupported_range")
                row["category"] = spec["operation"]
                if not url or url == "missing":
                    raise ValueError("missing_url")
                path = cache / cache_name(url)
                if not path.is_file():
                    row["detail"] = acquisition_errors.get(url, "File absent from the local workbook cache")
                    raise ValueError("workbook_unavailable")
                if path not in hashes:
                    hashes[path] = common.digest(path)
                row["input_sha256"] = hashes[path]
                if not common.selected(args, key, count):
                    raise ValueError("not_selected")
                try:
                    with ZipFile(path) as archive:
                        if any(n.startswith(("xl/drawings/", "xl/pivot", "xl/activeX/", "xl/externalLinks/", "xl/charts/")) for n in archive.namelist()):
                            raise ValueError("unsupported_workbook_features")
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", UserWarning)
                        book = load_workbook(path)
                except Exception as exc:
                    raise ValueError("unreadable_or_unsupported_workbook") from exc
                sheet = book.active
                words = record["input"]
                sheets = []
                for name in book.sheetnames:
                    pattern = re.escape(name)
                    if numbered := re.fullmatch(r"sheet\s*(\d+)", name, re.I):
                        pattern = r"sheet\s*" + numbered[1]
                    if re.search(r"(?<!\w)" + pattern + r"(?!\w)", words, re.I):
                        sheets.append(name)
                implicit = not sheets and len(book.sheetnames) == 1 and not re.search(r"\b(?:work)?sheet\w*", words, re.I)
                if sheet is None or (sheets != [sheet.title] and not implicit):
                    raise ValueError("ambiguous_or_conflicting_sheet")
                spec["sheet"] = sheet.title
                if formulas:
                    configure_formula(book, spec)
                try:
                    if apply(book, spec) == 0:
                        raise ValueError("input_already_satisfies_task")
                except AttributeError as exc:
                    raise ValueError("unsupported_cell") from exc
                task = root / key
                common.task_files(task, dataset, key, spec["operation"], "Microsoft InstructExcel",
                    words + ("\nEnter a spreadsheet formula in the requested result cell. It must update when the source values change." if formulas else "") + "\n\nInput workbook: `/mnt/spreadsheet_data/input.xlsx`.\nSave the completed workbook to `/mnt/spreadsheet_output/output.xlsx`.",
                    path, "output.xlsx")
                book.save(task / "tests/expected.xlsx")
                if not equivalent(book, load_workbook(task / "tests/expected.xlsx")):
                    shutil.rmtree(task)
                    raise ValueError("roundtrip_mismatch")
                shutil.copyfile(task / "tests/expected.xlsx", task / "solution/expected.xlsx")
                common.script(task / "solution/solve.sh", "cp /solution/expected.xlsx /mnt/spreadsheet_output/output.xlsx")
                shutil.copyfile(common.HERE / "atomic_grade.py", task / "tests/grade.py")
                if formulas:
                    shutil.move(task / "tests/grade.py", task / "tests/atomic_grade.py")
                    shutil.copyfile(common.HERE / "formula_grade.py", task / "tests/grade.py")
                common.dump(task / "tests/target.json", spec)
                sha = hashes[path]
                row.update(directory=key, group=sha, input_sha256=sha, cases=1, assertion=spec)
                count += 1
            except ValueError as exc:
                row["reason"] = str(exc)
                if exc.__cause__ is not None:
                    row["detail"] = str(exc.__cause__)
        common.finish(root, args, dataset, source, rows, display_name="instructExcel 派生的公式题" if formulas else NAME, upstream_url="https://github.com/microsoft/InstructExcel", workbook_rights="Third-party source specific; no blanket redistribution grant.")


def main(*, formulas=False):
    p = common.parser(__doc__)
    p.add_argument("--workbook-cache", type=Path)
    prepare(p.parse_args(), formulas=formulas)
