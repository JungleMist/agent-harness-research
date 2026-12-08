"""Shared packaging for the atomic workbook and cross-case script datasets."""
import argparse
import csv
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ..spreadsheetbench_v2.adapter import SpreadsheetBenchV2Adapter, TEMPLATE, digest, write_shared_environment

HERE = Path(__file__).resolve().parent
IMAGE = SpreadsheetBenchV2Adapter.default_image()


def workbook_library():
    """Use the project's existing pinned offline wheels without changing its venv."""
    for package in ("openpyxl", "et_xmlfile"):
        wheel, = (TEMPLATE / "environment/wheels").glob(package + "-*.whl")
        sys.path.insert(0, str(wheel))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--task-ids", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    return p


@contextmanager
def staging(args, adapter, *inputs):
    dest = args.output_dir.resolve()
    for path in (args.dataset_root, HERE, *inputs):
        other = path.resolve()
        if dest.is_relative_to(other) or other.is_relative_to(dest):
            raise ValueError(f"Output overlaps protected path: {other}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".dataset-") as temporary:
        parent = Path(temporary)
        new = parent / "new"
        new.mkdir()
        if dest.exists() and any(dest.iterdir()):
            manifest = dest / "conversion_manifest.json"
            if not args.overwrite or not manifest.is_file() or json.loads(manifest.read_text()).get("adapter") != adapter:
                raise FileExistsError(f"Refusing to replace {dest}")
        previous = dest.stat() if dest.exists() else None
        yield new
        current = dest.stat() if dest.exists() else None
        if (current is None) != (previous is None) or (current and
                (current.st_ino, current.st_mtime_ns) != (previous.st_ino, previous.st_mtime_ns)):
            raise FileExistsError(f"Output changed during conversion: {dest}")
        old = parent / "old"
        if dest.exists():
            dest.rename(old)
        try:
            new.rename(dest)
        except BaseException:
            if old.exists():
                old.rename(dest)
            raise


def selected(args, record_id, generated):
    return (not args.task_ids or record_id in args.task_ids) and (args.limit is None or generated < args.limit)


def finish(root, args, adapter, source, records, **extra):
    write_shared_environment(root)
    known = {r["id"] for r in records}
    if unknown := set(args.task_ids or []) - known:
        raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    groups = defaultdict(list)
    for row in records:
        if "directory" in row:
            groups[row["group"]].append(row["directory"])
    splits = {"development": [], "pilot": [], "test": []}
    for group, names in sorted(groups.items()):
        bucket = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
        splits["development" if bucket < 5 else "pilot" if bucket < 8 else "test"].extend(names)
    pilot_pool = set(splits["pilot"])
    strata = defaultdict(list)
    for row in records:
        if row.get("directory") in pilot_pool:
            strata[row["category"]].append(row["directory"])
    limit = 15 if adapter == "spreadsheetbench-v1" else 6
    def pilot_order(name):
        return hashlib.sha256(("20261207/" + name).encode()).hexdigest()
    pilot = {category: sorted(names, key=pilot_order)[:limit] for category, names in sorted(strata.items())}
    dump(root / "groups.json", {"groups": groups, "splits": splits, "pilot_seed": 20261207,
                                "pilot_per_category": limit, "pilot_task_ids": pilot})
    rev = subprocess.run(["git", "-C", str(args.dataset_root), "rev-parse", "HEAD"], capture_output=True, text=True)
    with (root / "excluded.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["id", "reason", "detail"])
        writer.writerows((r["id"], r["reason"], r.get("detail", "")) for r in records if "reason" in r)
    counts = Counter(r.get("reason", "generated") for r in records)
    dump(root / "conversion_manifest.json", {"adapter": adapter, "source": str(source),
         "source_sha256": digest(source), "checkout_commit": rev.stdout.strip() or None,
         "shared_environment": {"directory": "_shared_environment", "docker_image": IMAGE}, "counts": counts, "records": records, **extra})
    print(adapter, dict(counts))


def task_files(task, adapter, source_id, category, author, instruction, workbook, artifact):
    for child in ("environment", "tests", "solution"):
        (task / child).mkdir(parents=True)
    shutil.copyfile(workbook, task / "environment/input.xlsx")
    text = (TEMPLATE / "task.toml").read_text().replace("spreadsheetbench-v2", adapter).replace(
        "SpreadsheetBench-2 (RUCKBReasoning)", author)
    for token, value in (("NAME", task.name), ("CATEGORY", category), ("ID", source_id), ("DOCKER_IMAGE", IMAGE)):
        text = text.replace('"@' + token + '@"', json.dumps(value)).replace("@" + token + "@", value)
    text = text.replace("[verifier]\n", '[verifier]\nenvironment_mode = "separate"\n')
    text += f'\n[[artifacts]]\nsource = "/mnt/spreadsheet_output/{artifact}"\ndestination = "submission/{artifact}"\n'
    (task / "task.toml").write_text(text)
    dump(task / "environment/docker-compose.yaml", {"services": {"main": {"pull_policy": "never",
         "network_mode": "none", "volumes": [{"type": "bind", "source": "./input.xlsx",
         "target": "/mnt/spreadsheet_data/input.xlsx", "read_only": True, "bind": {"create_host_path": False}}]}}})
    (task / "instruction.md").write_text(instruction + "\n")
    script(task / "tests/test.sh", "mkdir -p /logs/verifier\nrm -f /logs/verifier/reward.{txt,json}\npython -I /tests/grade.py")


def script(path, contents):
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + contents + "\n")
    path.chmod(0o755)
