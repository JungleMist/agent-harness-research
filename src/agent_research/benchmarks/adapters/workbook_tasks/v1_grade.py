"""SpreadsheetBench v1 value grader. Numeric normalization adapted from
RUCKBReasoning/SpreadsheetBench 49b73a9, CC BY-SA 4.0.
"""
from datetime import datetime, time
import json
import os
from pathlib import Path
from zipfile import BadZipFile
import shutil
import signal
import subprocess
import sys
import tempfile

from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries


def normalized(value):
    if isinstance(value, datetime):
        delta = value - datetime(1899, 12, 30)
        return round(delta.days + delta.seconds / 86400, 0)
    if isinstance(value, time):
        return str(value)[:-3]
    if value is None or value == "":
        return None
    if isinstance(value, (str, int, float)):
        try:
            return round(float(value), 2)
        except ValueError:
            pass
    return value


def values(path, ranges):
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        result = []
        for sheet, area in ranges:
            ws = book[sheet]
            left, top, right, bottom = range_boundaries(area)
            # Ignore unreliable dimension metadata and include trailing blanks.
            ws.reset_dimensions()
            cells = [normalized(v) for row in ws.iter_rows(min_col=left, min_row=top,
                     max_col=right, max_row=bottom, values_only=True) for v in row]
            result.extend(cells + [None] * ((bottom-top+1)*(right-left+1)-len(cells)))
        return result
    finally:
        book.close()


def recalculated_ranges(source, refreshed_file, ranges):
    """Track sheet identities through a LibreOffice save that only renames sheets."""
    def titles(path):
        wb = load_workbook(path, read_only=True)
        try:
            return wb.sheetnames
        finally:
            wb.close()

    before, after = titles(source), titles(refreshed_file)
    if before == after:
        return ranges
    if len(before) != len(after) or any(name in after and after.index(name) != i
                                         for i, name in enumerate(before)):
        raise ValueError("Cannot map sheets after LibreOffice recalculation")
    renamed = dict(zip(before, after))
    return [(renamed[sheet], area) for sheet, area in ranges]


def refreshed_values(source, dest, ranges):
    result = refreshed(source, dest)
    return values(result, recalculated_ranges(source, result, ranges))


def refreshed(path, dest):
    dest.mkdir()
    result = subprocess.run(["soffice", "-env:UserInstallation=" + (dest / "profile").as_uri(),
            "--headless", "--convert-to", "xlsx", "--outdir", str(dest), str(path)],
            capture_output=True, timeout=75)
    output = dest / (path.stem + ".xlsx")
    if result.returncode or not output.is_file():
        raise ValueError(f"LibreOffice failed to save {path.name}")
    return output


def run_case(source, submission, work, uid):
    from case_sandbox import restrict
    (work / "out").mkdir()
    os.chown(work / "out", uid, uid)
    shutil.copyfile(source, work / "input.xlsx")
    shutil.copyfile(submission, work / "solve.py")
    work.chmod(0o755)
    with subprocess.Popen([sys.executable, "-I", "solve.py", "input.xlsx", "out/output.xlsx"],
            cwd=work, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work / "out"),
                 "TMPDIR": str(work / "out"), "OPENBLAS_NUM_THREADS": "1"},
            preexec_fn=lambda: restrict(work, uid)) as proc:
        try:
            return "ok" if proc.wait(timeout=60) == 0 else "script_error"
        except subprocess.TimeoutExpired:
            return "script_timeout"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from case_sandbox import require_landlock

    root = Path("/tests")
    root.chmod(0o700)
    cfg = json.loads((root / "cases.json").read_text())
    submission = Path("/mnt/spreadsheet_output/solve.py")
    log = Path("/logs/verifier")
    for name in ("reward.json", "cases.json"):
        (log / name).unlink(missing_ok=True)
    require_landlock()
    version = subprocess.check_output(["soffice", "--version"], text=True).strip()
    if not version.startswith("LibreOffice 7.0.4.2 "):
        raise RuntimeError(f"Unsupported recalculation version: {version}")
    cases = []
    for idx, case in enumerate(cfg):
        src, golden = root / case["input"], root / case["golden"]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            expected = refreshed_values(golden, work / "golden-cache", case["ranges"])
            refreshed_input = refreshed(src, work / "input-cache")
            copied = case["copy_has_sheets"] and values(refreshed_input, recalculated_ranges(
                src, refreshed_input, case["ranges"])) == expected
            # Private references stay outside the script's accessible directory.
            public = Path(tempfile.mkdtemp())
            try:
                status = run_case(src, submission, public, 20001 + idx) if submission.is_file() else "missing_script"
                output = public / "out/output.xlsx"
                passed = False
                if status == "ok":
                    if output.is_symlink() or not output.is_file():
                        status = "missing_output"
                    else:
                        try:
                            passed = refreshed_values(output, work / "output-cache", case["ranges"]) == expected
                            status = "passed" if passed else "wrong_values"
                        except (KeyError, ValueError, TypeError, SyntaxError, BadZipFile, subprocess.TimeoutExpired):
                            status = "invalid_output"
            finally:
                shutil.rmtree(public)
        cases.append({"case": case["index"], "status": status, "passed": passed, "copy_input_pass": copied})
        (log / "cases.json").write_text(json.dumps({"libreoffice": version, "cases": cases}, indent=2))
    hard = int(all(c["passed"] for c in cases))
    rewards = {"reward": hard, "hard_restriction": hard,
               "soft_restriction": sum(c["passed"] for c in cases)/len(cases),
               "copy_input_hard": int(all(c["copy_input_pass"] for c in cases))}
    (log / "reward.json").write_text(json.dumps(rewards))


if __name__ == "__main__":
    main()
