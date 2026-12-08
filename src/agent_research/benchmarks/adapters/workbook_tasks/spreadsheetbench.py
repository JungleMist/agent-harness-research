"""Convert the 912-question SpreadsheetBench v1 release to cross-case Harbor tasks."""
import base64
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from . import common
common.workbook_library()
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries
from .v1_grade import values

NAME = "spreadsheetbench-v1"
ARCHIVE = "spreadsheetbench_912_v0.1.tar.gz"
CELL = r"[A-Z]{1,3}[1-9][0-9]{0,6}"


@contextmanager
def release(root):
    if (root / "dataset.json").is_file():
        yield root, root / "dataset.json"
        return
    archive = root / "data" / ARCHIVE
    if not archive.exists():
        archive = root / ARCHIVE
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(archive) as tar:
        for item in tar:
            if not item.isfile() or item.name.startswith("__MACOSX/"):
                continue
            dest = (Path(tmp) / item.name).resolve()
            if not dest.is_relative_to(Path(tmp).resolve()):
                raise ValueError("Invalid archive path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                shutil.copyfileobj(tar.extractfile(item), f)
        index, = Path(tmp).rglob("dataset.json")
        yield index.parent, archive


def sheets(path):
    wb = load_workbook(path, read_only=True)
    try:
        return wb.sheetnames
    finally:
        wb.close()


def ranges(record, names, fixes):
    result = []
    for target in record["answer_position"].split(","):
        sheet, sep, area = target.strip().rpartition("!")
        area = area.strip().strip("'").upper().replace("$", "").replace("：", ":")
        if area != target.strip().rpartition("!")[2] and sep:
            fixes.add(f"normalized quoted range {target}")
        if not re.fullmatch(rf"{CELL}(?::{CELL})?", area):
            raise ValueError(f"invalid_range: {target}")
        x, y, xx, yy = range_boundaries(area)
        if not (x <= xx <= 16384 and y <= yy <= 1048576):
            raise ValueError(f"invalid_range: {target}")
        label = sheet.strip("'").replace("''", "'") if sep else record.get("answer_sheet") or names[0]
        matches = [name for name in names if name.strip().casefold() == str(label).strip().casefold()]
        if len(matches) != 1:
            raise ValueError(f"unresolved_sheet: {label}")
        name = matches[0]
        if not sep and name != names[0]:
            fixes.add(f"answer_sheet {name} overrides first sheet {names[0]}")
        result.append((name, area))
    return result


def case_files(folder, key, fixes):
    cases = {}
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        m = re.fullmatch(r"(\d+)_(.+)_(input|answer)(\s*)\.xlsx", path.name, re.I)
        if not m:
            raise ValueError(f"unrecognized_file: {path.name}")
        idx, file_id, role, space = m.groups()
        if space or file_id != key:
            fixes.add(f"resolved {path.name} by case index and role in {folder.name}")
        case = cases.setdefault(int(idx), {})
        if role.lower() in case:
            raise ValueError(f"ambiguous_case_file: {path.name}")
        case[role.lower()] = path
    if not cases or sorted(cases) != list(range(1, max(cases)+1)) or any(set(c) != {"input","answer"} for c in cases.values()):
        raise ValueError("incomplete_case_pairs")
    return sorted(cases.items())


def generate(root, raw, row, record, official, issues):
    key = row["id"]
    folder = (raw / record["spreadsheet_path"]).resolve()
    if not folder.is_relative_to(raw.resolve()) or not folder.is_dir():
        raise ValueError("missing_case_folder")
    fixes = set()
    pairs = case_files(folder, key, fixes)
    if official and len(pairs) != 3:
        raise ValueError(f"incomplete_official_cases: found {len(pairs)} pairs; upstream scores three slots")
    checks, oracle, hashes = [], {}, []
    signatures = {}
    copied = True
    for idx, pair in pairs:
        src, gold = pair["input"], pair["answer"]
        golden_sha = common.digest(gold)
        if golden_sha in issues:
            raise ValueError("invalid_recalculated_reference: " + issues[golden_sha]["reason"])
        positions = ranges(record, sheets(gold), fixes)
        input_sheets = sheets(src)
        has_sheets = all(sheet in input_sheets for sheet, _ in positions)
        expected = values(gold, positions)
        copy_pass = has_sheets and expected == values(src, positions)
        copied &= copy_pass
        checks.append({"index": idx, "ranges": positions, "input": f"{idx}-input.xlsx",
                       "golden": f"{idx}-golden.xlsx", "copy_has_sheets": has_sheets})
        sha = common.digest(src)
        hashes.append({"index":idx, "input":src.name, "input_sha256":sha,
                       "golden":gold.name, "golden_sha256":golden_sha, "cached_copy_pass":copy_pass})
        encoded = base64.b64encode(gold.read_bytes()).decode()
        if sha in signatures and signatures[sha] != (positions, expected):
            raise ValueError("identical_input_conflicting_goldens")
        oracle.setdefault(sha, encoded)
        signatures[sha] = (positions, expected)
    task = root / ("v1-" + key.lower().replace("_", "-"))
    text = (record["instruction"] + "\n\nInstruction type: " + record["instruction_type"]
            + "\nAnswer position: " + record["answer_position"])
    if record.get("answer_sheet"):
        text += "\nAnswer sheet: " + record["answer_sheet"]
    text += ("\n\nInspect the example at /mnt/spreadsheet_data/input.xlsx. Save a reusable Python script to "
             "/mnt/spreadsheet_output/solve.py. Each case runs python solve.py INPUT.xlsx OUTPUT.xlsx. "
             "Read the first argument and write the resulting workbook to the second argument.")
    common.task_files(task, NAME, key, record["instruction_type"], "SpreadsheetBench (RUCKBReasoning)",
                      text, pairs[0][1]["input"], "solve.py")
    tests = task / "tests"
    for (idx, pair), cfg in zip(pairs, checks):
        shutil.copyfile(pair["input"], tests / cfg["input"])
        shutil.copyfile(pair["answer"], tests / cfg["golden"])
    common.dump(tests / "cases.json", checks)
    for src,dst in (("v1_grade.py", "grade.py"), ("case_sandbox.py","case_sandbox.py")):
        shutil.copyfile(common.HERE / src, tests / dst)
    # Fixture-only packaging oracle. No answers or digest lookup in the agent image.
    (task / "solution/solve.py").write_text("import sys, hashlib, base64\nfrom pathlib import Path\n"
         + "answers = " + repr(oracle) + "\nPath(sys.argv[2]).write_bytes(base64.b64decode("
         + "answers[hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()]))\n")
    common.script(task / "solution/solve.sh", "cp /solution/solve.py /mnt/spreadsheet_output/solve.py")
    row.update(directory=task.name, group=key, files=hashes, cases=len(checks),
               corrections=sorted(fixes), cached_copy_hard=copied)


def prepare(args):
    with common.staging(args, NAME) as root, release(args.dataset_root) as (raw, source):
        issues = json.loads((common.HERE/"reference_issues.json").read_text())["golden_sha256"]
        rows, seen, count = [], set(), 0
        records = json.loads((raw / "dataset.json").read_text())
        official = source.name == ARCHIVE or len(records) == 912
        for record in records:
            key = str(record["id"])
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in seen:
                raise ValueError(f"Unsafe or duplicate source id {key}")
            seen.add(key)
            row = {"id": key, "category": record["instruction_type"], "source_position": record["answer_position"],
                   "source_sheet": record.get("answer_sheet")}
            rows.append(row)
            if not common.selected(args, key, count):
                row["reason"] = "not_selected"
                continue
            try:
                generate(root, raw, row, record, official, issues)
                count += 1
            except (ValueError, BadZipFile, ParseError, KeyError) as exc:
                if (root / ("v1-" + key.lower().replace("_", "-"))).exists():
                    raise  # Packaging failures invalidate the staging directory.
                row["reason"] = str(exc).partition(":")[0]
                row["detail"] = str(exc)
                folder = raw / record["spreadsheet_path"]
                if folder.resolve().is_relative_to(raw.resolve()) and folder.is_dir():
                    row["source_files"] = sorted(p.name for p in folder.iterdir() if p.is_file())
        copies = sum(r.get("cached_copy_hard", False) for r in rows)
        declared = {Path(r["spreadsheet_path"]).as_posix() for r in records}
        orphan_folders = sorted(p.relative_to(raw).as_posix() for p in (raw / "spreadsheet").iterdir()
                                if p.is_dir() and p.relative_to(raw).as_posix() not in declared)
        (root / "NOTICE").write_text("SpreadsheetBench by RUCKBReasoning, CC BY-SA 4.0\n"
            "https://github.com/RUCKBReasoning/SpreadsheetBench\nhttps://creativecommons.org/licenses/by-sa/4.0/\n"
            "Adaptations: local case pairing, answer sheet resolution, isolated script execution and scoring.\n")
        common.finish(root, args, NAME, source, rows, unreferenced_folders=orphan_folders, cached_copy_baseline={"passed":copies, "scored":count,
                      "fraction":copies/count if count else None})


def main():
    prepare(common.parser(__doc__).parse_args())
