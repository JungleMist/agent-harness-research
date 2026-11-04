"""Path/recalculation wrapper around the unchanged repository evaluator."""

import argparse
import importlib.util
import json
import shutil
import tempfile
import traceback
from pathlib import Path
from zipfile import is_zipfile


FIXTURES = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recalculate(paths):
    """Use the original UNO implementation, with explicit failure detection."""
    lo = load_module("benchmark_recalculation", FIXTURES / "open_spreadsheet.py")
    before = {p: p.stat().st_mtime_ns for p in paths}
    try:
        if not lo.start_libreoffice_service():
            raise RuntimeError("LibreOffice service did not start")
        lo.batch_open_files([str(p) for p in paths])
        # The upstream helper logs and swallows errors; require every file to
        # have been replaced by its freshly recalculated temporary workbook.
        failed = [str(p) for p in paths if p.stat().st_mtime_ns == before[p] or not is_zipfile(p)]
        if failed:
            raise RuntimeError(f"LibreOffice did not save recalculated workbooks: {failed}")
    finally:
        lo.stop_libreoffice_service()


def grade(output_dir: Path, *, refresh=True) -> dict:
    config = json.loads((FIXTURES / "config.json").read_text())
    record = dict(config["record"])
    record["spreadsheet_path"] = config["input_name"]
    record["golden_response_path"] = "golden.xlsx"
    evaluator = load_module("benchmark_evaluation", FIXTURES / "evaluation.py")
    with tempfile.TemporaryDirectory(prefix="spreadsheetbench-verifier-") as directory:
        work = Path(directory)
        # Recalculate disposable copies; do not modify source/agent artifacts.
        inputs = work / config["input_name"]
        golden = work / "golden.xlsx"
        shutil.copyfile(FIXTURES / "reference" / config["input_name"], inputs)
        shutil.copyfile(FIXTURES / "reference/golden.xlsx", golden)
        outputs = work / "outputs"
        outputs.mkdir()
        output = outputs / f"{record['id']}_output.xlsx"
        delivered = output_dir / output.name
        if delivered.is_file():
            shutil.copyfile(delivered, output)
        formula_mode = config["category"] == "Debugging" and "Embedded" in config["input_name"]
        if refresh and not formula_mode and output.is_file() and is_zipfile(output):
            recalculate([inputs, golden, output])
        result, missing = evaluator.process_single_item(
            record, str(work), str(outputs), {}, config["category"]
        )
    return {**result, "missing_output": missing, "comparison": "formula" if formula_mode else "value"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/spreadsheet_output"))
    parser.add_argument("--log-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    # Harbor reads reward.json as a mapping of metric names to scores.
    # Remove both formats so a failed rerun cannot expose stale rewards.
    reward = args.log_dir / "reward.json"
    for name in ("reward.txt", "reward.json"):
        (args.log_dir / name).unlink(missing_ok=True)
    try:
        result = grade(args.output_dir)
    except Exception:
        (args.log_dir / "result.json").write_text(json.dumps({"verifier_error": traceback.format_exc()}, indent=2) + "\n")
        raise
    (args.log_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    rewards = {"reward": float(result["accuracy"]),
               "regression_accuracy": float(result["regression_accuracy"]),
               "modification_accuracy": float(result["modification_accuracy"])}
    reward.write_text(json.dumps(rewards, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
