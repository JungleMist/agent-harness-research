"""Measure the copy-input control in the verifier image, with optional upstream parity."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from collections import Counter
import sys


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", type=Path, help="Original v1 evaluation.py")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    version = subprocess.check_output(["soffice","--version"], text=True).strip()
    if not version.startswith("LibreOffice 7.0.4.2 "):
        raise ValueError(f"Use the task verifier image: {version}")
    manifest = json.loads((args.tasks_dir/"conversion_manifest.json").read_text())
    tasks = [r for r in manifest["records"] if "directory" in r]
    if manifest["adapter"] != "spreadsheetbench-v1" or not tasks:
        raise ValueError("Expected generated SpreadsheetBench v1 tasks")
    grader = read_module("v1_grader", args.tasks_dir/tasks[0]["directory"]/"tests/grade.py")
    original = read_module("upstream", args.upstream) if args.upstream else None

    def audit(chunk):
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dest = work/"refreshed"
            dest.mkdir()
            paths = []
            cases = []
            for task in chunk:
                tests = args.tasks_dir/task["directory"]/"tests"
                for c in json.loads((tests/"cases.json").read_text()):
                    pair = []
                    for role in ("input","golden"):
                        file = work/(task["directory"]+"-"+c[role])
                        shutil.copyfile(tests/c[role], file)
                        paths.append(file)
                        pair.append(dest/file.name)
                    cases.append((task, c, *pair))
            subprocess.run(["soffice", "-env:UserInstallation="+(work/"profile").as_uri(),
                            "--headless","--convert-to","xlsx","--outdir",str(dest),
                            *map(str,paths)], capture_output=True, check=True, timeout=600)
            for task, c, inp, gold in cases:
                item = {"id":task["id"], "case":c["index"]}
                try:
                    gold_ranges = grader.recalculated_ranges(work/gold.name, gold, c["ranges"])
                    expected = grader.values(gold, gold_ranges)
                    if not inp.is_file():
                        raise ValueError("Missing recalculated input")
                    score = c["copy_has_sheets"] and expected == grader.values(inp, grader.recalculated_ranges(
                        work/inp.name, inp, c["ranges"]))
                    item["copy_pass"] = score
                    if original:
                        position = ",".join(f"'{sheet}'!{area}" for sheet,area in gold_ranges)
                        item["upstream"] = original.compare_workbooks(gold,inp,task["category"],position)[0]
                except Exception as exc:
                    item["error"] = str(exc)
                rows.append(item)
        return rows

    by_task = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(audit, (tasks[i:i+6] for i in range(0,len(tasks),6))):
            for case in rows:
                by_task.setdefault(case["id"], []).append(case)
    outcomes = Counter()
    for cases in by_task.values():
        if any("error" in c for c in cases):
            outcomes["unscored"] += 1
        elif all(c["copy_pass"] for c in cases):
            outcomes["passed"] += 1
        else:
            outcomes["failed"] += 1
    mismatches = [c for cases in by_task.values() for c in cases if "upstream" in c and c["upstream"] != c["copy_pass"]]
    report = {"upstream_sha256": hashlib.sha256(args.upstream.read_bytes()).hexdigest() if original else None,
              "libreoffice":version,"counts":outcomes,"source_sha256":manifest["source_sha256"],
              "upstream_parity_checked":bool(original),"mismatches":mismatches,"cases":by_task}
    with args.output.open("x") as f:
        json.dump(report,f,indent=2)
    print(dict(outcomes), f"parity mismatches {len(mismatches)}",file=sys.stderr)


if __name__ == "__main__":
    main()
