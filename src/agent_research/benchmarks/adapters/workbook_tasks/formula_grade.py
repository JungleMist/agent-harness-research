"""Grade a formula workbook on its original inputs and two numeric variations."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atomic_grade import equivalent


def evaluate(expected_path, actual_path, spec, work):
    expected = load_workbook(expected_path)
    try:
        actual = load_workbook(actual_path)
    except Exception:
        return False
    sheet, target = spec["sheet"], spec["range"]
    if sheet not in actual or actual[sheet][target].data_type != "f":
        return False
    submitted = actual[sheet][target].value
    actual[sheet][target].value = expected[sheet][target].value
    if not equivalent(expected, actual):
        return False
    actual[sheet][target].value = submitted
    files = []
    for variant in range(3):
        for role, book in (("gold", expected), ("answer", actual)):
            if variant:
                for i, address in enumerate(spec["numeric_inputs"]):
                    book[sheet][address].value = (i + 1) * 3.25 if variant == 1 else 71 - (i + 1) ** 2
            path = work / f"{variant}-{role}.xlsx"
            book.save(path)
            files.append(path)
    dest = work / "recalculated"
    dest.mkdir()
    subprocess.run(["soffice", "-env:UserInstallation=" + (work / "profile").as_uri(),
                    "--headless", "--convert-to", "xlsx", "--outdir", str(dest), *map(str, files)],
                   check=True, timeout=180, capture_output=True)
    for variant in range(3):
        def result(role):
            book = load_workbook(dest / f"{variant}-{role}.xlsx", data_only=True, read_only=True)
            try:
                return book.worksheets[expected.sheetnames.index(sheet)][target].value
            finally:
                book.close()
        gold = result("gold")
        if type(gold) not in (int, float) or not math.isfinite(gold):
            raise ValueError("Reference failed numeric recalculation")
        try:
            value = result("answer")
        except (FileNotFoundError, KeyError, ValueError):
            return False
        if type(value) not in (int, float) or not math.isclose(value, gold, rel_tol=1e-10, abs_tol=1e-9):
            return False
    return True


if __name__ == "__main__":
    tests = Path("/tests")
    with tempfile.TemporaryDirectory() as tmp:
        passed = evaluate(tests / "expected.xlsx", Path("/mnt/spreadsheet_output/output.xlsx"),
                          json.loads((tests / "target.json").read_text()), Path(tmp))
    Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": int(passed)}))
