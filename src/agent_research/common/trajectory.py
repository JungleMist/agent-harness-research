"""Collect Harbor trajectories per task from an existing run directory.

No dataset access, Harbor import, Docker or model calls are needed.

CLI: python -m agent_research.common.trajectory --output /path/to/run
Exports: /path/to/run/trajectories/<task>.json and trajectories/index.json.
Each task retains all attempts, original trajectory objects, rewards, and issues.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import quote


_EXPORT_DIR = "trajectories"


def _read(path: Path, issues: list[str]) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as error:
        issues.append(f"{path}: {error}")
        return None


def _native_files(directory: Path) -> list[Path]:
    """Native chat trajectories are named <harness-format>.trajectory.json."""
    return sorted(path for path in directory.glob("*.trajectory.json") if path.is_file()) if directory.is_dir() else []


def _trials(root: Path):
    """Discover trial roots, excluding our exports and workbook/log artifacts."""
    for directory, dirs, files in os.walk(root, followlinks=False):
        has_agent_dir = "agent" in dirs
        dirs[:] = sorted(d for d in dirs if d not in {
            _EXPORT_DIR, "artifacts", "verifier", "__pycache__", ".git"}
            and not (Path(directory) / d).is_symlink())
        path = Path(directory)
        has_agent_trace = has_agent_dir and (
            (path / "agent/trajectory.json").is_file() or bool(_native_files(path / "agent")))
        has_root_trace = any(name == "trajectory.json" or name.endswith(".trajectory.json") for name in files)
        if not (has_agent_trace or has_root_trace or "result.json" in files or "config.json" in files):
            continue
        issues = []
        result = _read(path / "result.json", issues)
        if result is None:
            issues.append(f"{path / 'result.json'}: result unavailable (unfinished or invalid)")
            result = {}
        config = _read(path / "config.json", issues) or result.get("config") or {}
        is_trial = (has_agent_trace or (has_root_trace and "__" in path.name)
                    or "task_name" in result or (isinstance(config, dict) and "task" in config)
                    or ("__" in path.name and "result.json" in files))
        if is_trial:
            yield path, result, config, issues
            dirs[:] = []


def _load_trajectory(trial: Path, root: Path, issues: list[str]):
    # Prefer ATIF; keep the original object without flattening messages or tools.
    def candidates():
        yield trial / "agent/trajectory.json", "atif", "steps"
        yield trial / "trajectory.json", "atif", "steps"
        for directory in (trial / "agent", trial):
            for path in _native_files(directory):
                yield path, path.name.removesuffix(".trajectory.json"), "messages"

    for candidate, kind, field in candidates():
        value = _read(candidate, issues)
        if value is None:
            continue
        if not isinstance(value.get(field), list):
            issues.append(f"{candidate}: expected {field} list")
            continue
        return value, candidate.relative_to(root).as_posix(), kind
    issues.append(f"{trial}: no readable trajectory")
    return None, None, None


def _attempt_metadata(trial: Path, root: Path, result: dict, issues: list[str]) -> dict:
    verifier = result.get("verifier_result") or {}
    return {
        "trial": result.get("trial_name") or trial.name,
        "task_name": result.get("task_name"),
        "source_trial": trial.relative_to(root).as_posix(),
        "source_trajectory": None,
        "format": None,
        "rewards": verifier.get("rewards") if isinstance(verifier, dict) else None,
        "agent_result": result.get("agent_result"),
        "exception_info": result.get("exception_info"),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "trajectory": None,
        "issues": issues,
    }


def _write(path: Path, value: dict) -> None:
    """Replace complete JSON exports atomically, without introducing run locks."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".trajectory-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, ensure_ascii=False, indent=2))
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _filename(task: str) -> str:
    name = quote(task, safe="-_.")
    if len(name) > 180 or name in {".", "..", "index"}:
        name = name[:100] + "-" + hashlib.sha256(task.encode()).hexdigest()[:16]
    return name + ".json"


def summarize_trajectories(output: str | Path) -> dict:
    """Write output/trajectories/<task>.json and index.json; return the index.

    Supports batch output/tasks/<task>/jobs/<job>/<trial>, single-task launcher
    output/jobs/<job>/<trial>, and ordinary Harbor job/trial directories.
    Multiple attempts are retained, never reduced to the last or best reward.
    """
    root = Path(output).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Output directory does not exist: {root}")
    grouped: dict[str, dict] = {}
    discovery_issues: list[str] = []
    batch_tasks = root / "tasks"

    def register(name: str) -> dict:
        return grouped.setdefault(name, {"schema_version": 1, "task": name, "attempts": [], "issues": []})

    if batch_tasks.is_dir():
        for task in sorted(batch_tasks.iterdir()):
            if task.is_dir() and not task.is_symlink():
                register(task.name)
    manifest = root / "tasks.nul"
    if manifest.is_file():
        for entry in manifest.read_bytes().split(b"\0"):
            if entry:
                register(Path(os.fsdecode(entry)).name)
    # Group only metadata. A batch can contain gigabytes of tool observations.
    for trial, result, config, issues in _trials(root):
        attempt = _attempt_metadata(trial, root, result, issues)
        if not isinstance(config, dict):
            issues.append(f"{trial}: invalid trial config")
            config = {}
        relative = trial.relative_to(root).parts
        if len(relative) >= 2 and relative[0] == "tasks":
            task_name = relative[1]
        else:
            task_name = attempt["task_name"]
            if not task_name:
                task_config = config.get("task") or {}
                task_name = (task_config.get("name") or Path(task_config.get("path") or "").name
                             if isinstance(task_config, dict) else None)
            task_name = task_name or trial.name.rsplit("__", 1)[0]
        register(str(task_name))["attempts"].append(attempt)
    if not grouped:
        raise ValueError(f"No Harbor tasks or trials found under: {root}")
    destination = root / _EXPORT_DIR
    if destination.is_symlink():
        raise ValueError(f"Export directory must not be a symlink: {destination}")
    destination.mkdir(exist_ok=True)
    index = {"schema_version": 1, "source_output": str(root), "task_count": len(grouped),
             "trial_count": 0, "trajectory_count": 0, "tasks": [], "issues": discovery_issues}
    for name, task in sorted(grouped.items()):
        if batch_tasks.is_dir():
            task["status"] = _read(batch_tasks / name / "status.json", task["issues"])
        attempts = task["attempts"]
        if not attempts:
            task["issues"].append("No Harbor trial found for this task (not started or unavailable)")
        attempts.sort(key=lambda item: Path(item["source_trial"]))
        for attempt in attempts:
            trial = root / attempt["source_trial"]
            attempt["trajectory"], attempt["source_trajectory"], attempt["format"] = _load_trajectory(
                trial, root, attempt["issues"])
        available = sum(a["trajectory"] is not None for a in attempts)
        filename = _filename(name)
        _write(destination / filename, task)
        index["trial_count"] += len(attempts)
        index["trajectory_count"] += available
        index["tasks"].append({"task": name, "file": filename, "trials": len(attempts),
                               "trajectories": available,
                               "issue_count": len(task["issues"]) + sum(len(a["issues"]) for a in attempts)})
        # The grouping table retains metadata, never previous tasks' observations.
        for attempt in attempts:
            attempt["trajectory"] = None
    _write(destination / "index.json", index)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize existing Harbor trajectories per task under OUTPUT/trajectories.")
    parser.add_argument("--output", type=Path, required=True, help="Existing Harbor run output directory; also receives the exports")
    args = parser.parse_args(argv)
    try:
        index = summarize_trajectories(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps({k: v for k, v in index.items() if k != "tasks"}, ensure_ascii=False, indent=2))
    print(f"Trajectories: {args.output.expanduser().resolve() / _EXPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
