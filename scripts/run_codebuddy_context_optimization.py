#!/usr/bin/env python3
"""Orchestrate the CodeBuddy GEPA/SkillOpt experiment matrix.

Each (method, dataset, seed_preset) cell runs sequentially through audit,
search/train and held-out evaluation with its own output directory. Independent
cells run in parallel through a bounded ThreadPoolExecutor; per-cell logs live
under ROOT/logs/. ``--model-tag`` selects the config filename suffix (default
``qwen9b``; e.g. ``qwen38-27b`` for the port-8000 cell).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("gepa", "skillopt")
DATASET_SPECS = (
    ("spreadsheetbench-v1-subset", "v1_%s"),
    ("instructexcel-workbook-atomic-expanded", "expanded"),
    ("instructexcel-derived-formulas", "formulas"),
)
PRESETS = ("weak", "standard", "strong")


def dataset_configs(model_tag: str):
    datasets = []
    for dataset, suffix in DATASET_SPECS:
        gepa = f"configs/experiments/gepa_codebuddy_{model_tag}_{suffix}.yaml"
        skill = f"configs/experiments/skillopt_codebuddy_{model_tag}_{suffix}.yaml"
        datasets.append((dataset, gepa, skill))
    return datasets


def phases(method: str):
    return ("audit", "search", "evaluate") if method == "gepa" else ("audit", "train", "evaluate")


def phase_done(method: str, phase: str, output: Path, preset: str) -> bool:
    if phase == "audit":
        return (output / "audit.json").is_file()
    if phase in {"search", "train"}:
        sub = "A/search" if method == "gepa" else "train"
        return (output / "seed_42" / sub / "search_cost.json").is_file()
    return (output / "seed_42" / "paired_report.json").is_file()


def run_cell(method: str, dataset: str, preset: str, root: Path, task_workers: int, configs,
             audit_workers: int | None = None, evaluate_workers: int | None = None):
    output = root / method / dataset / preset
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = root / "logs" / f"{method}_{dataset}_{preset}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    script = "run_gepa_experiment.py" if method == "gepa" else "run_skillopt_experiment.py"
    config = configs[method][dataset]
    if "%s" in config:
        config = config % preset
    command_base = [sys.executable, "-u", str(ROOT / "scripts" / script),
                    "--experiment-config", str(ROOT / config),
                    "--dataset", str(ROOT / "datasets" / dataset),
                    "--output", str(output)]
    if dataset != "spreadsheetbench-v1-subset":
        command_base += ["--seed-preset", preset]
    results = []
    for phase in phases(method):
        if phase_done(method, phase, output, preset):
            results.append((phase, "skipped"))
            continue
        workers = task_workers
        if phase == "audit" and audit_workers is not None:
            workers = audit_workers
        if phase == "evaluate" and evaluate_workers is not None:
            workers = evaluate_workers
        command = command_base + ["--phase", phase, "--workers", str(workers)]
        started = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== {time.strftime('%F %T')} {method} {dataset} {preset} phase={phase} ===\n")
            log.flush()
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        results.append((phase, process.returncode, round(time.time() - started, 1)))
        if process.returncode != 0:
            break
    return method, dataset, preset, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-tag", default="qwen9b")
    parser.add_argument("--cell-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=4)
    parser.add_argument("--audit-workers", type=int, default=None,
                        help="Optional per-cell workers for the audit phase")
    parser.add_argument("--evaluate-workers", type=int, default=None,
                        help="Optional per-cell workers for held-out evaluation")
    parser.add_argument("--skip", nargs="*", default=[], help="METHOD:DATASET:PRESET cells to skip")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    skipped = set(args.skip)
    cells = []
    for method in METHODS:
        for dataset, gepa_cfg, skill_cfg in dataset_configs(args.model_tag):
            configs = {"gepa": {dataset: gepa_cfg}, "skillopt": {dataset: skill_cfg}}
            for preset in PRESETS:
                if f"{method}:{dataset}:{preset}" in skipped:
                    continue
                cells.append((method, dataset, preset, configs))
    print(f"launching {len(cells)} cells with {args.cell_workers} cells x {args.task_workers} task workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.cell_workers) as pool:
        futures = {
            pool.submit(
                run_cell, method, dataset, preset, root, args.task_workers, configs,
                args.audit_workers, args.evaluate_workers,
            ): (method, dataset, preset)
            for method, dataset, preset, configs in cells
        }
        for future in as_completed(futures):
            method, dataset, preset = futures[future]
            try:
                result = future.result()
                print(time.strftime("%F %T"), "DONE", method, dataset, preset, result[3], flush=True)
            except BaseException as error:
                print(time.strftime("%F %T"), "ERROR", method, dataset, preset, repr(error), flush=True)


if __name__ == "__main__":
    main()
