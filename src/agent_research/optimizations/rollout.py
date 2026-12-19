"""Task-visible evidence shared by the GEPA and SkillOpt Harbor evaluators."""

import json
import re
import tomllib
from pathlib import Path


def summarize_action(name: str, args) -> dict:
    """Preserve operation kinds, omitting shell payloads, cell values and paths."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    args = args if isinstance(args, dict) else {}
    if name == "view_xlsx" and args.get("mode") in ("list", "content"):
        return {"tool": name, "mode": args["mode"]}
    if name in ("bash", "Bash"):
        operations = re.findall(
            r"\b(?:load_workbook|read_excel|save|copy|iter_rows|python3|libreoffice|ls|cp|test|mkdir)\b",
            str(args.get("command", "")),
        )
        return {"tool": "bash", "operations": list(dict.fromkeys(operations))}
    return {"tool": name}


def reject_context_overflow(item, native, trial):
    """Harbor reports transport failures on the trial even when the native exit is Other."""
    info = native.get("info") or {}
    metadata = (trial.get("agent_result") or {}).get("metadata") or {}
    errors = [item.get("model_failure"), info.get("exit_status"), item.get("error")]
    for record in (item, trial):
        exception = record.get("exception_info") or {}
        errors.extend((exception.get("exception_type"), exception.get("exception_message")))
    if (
        any(source.get("baseline_exit_reason") == "exit_context" for source in (info, metadata))
        or any(m.get("role") == "exit" and (m.get("extra") or {}).get("baseline_exit_reason") == "exit_context"
               for m in native.get("messages", []))
        or any("ContextWindowExceededError" in str(error) or "context_length_exceeded" in str(error)
               for error in errors)
    ):
        raise RuntimeError(
            f"Context window exceeded on task {item['task']}, fix model/context_management budgets before rerunning"
        )


REWARD_ONLY_TASK_PREFIXES = ("spreadsheetbench-v1/", "instructexcel-derived-formulas/")


def task_reward_only(dataset, task: str) -> bool:
    """Tasks whose verifier reports only a binary reward (no partial-credit metrics)."""
    path = Path(dataset) / task / "task.toml"
    try:
        name = tomllib.loads(path.read_text())["task"]["name"]
    except (OSError, KeyError, ValueError):
        return False
    return any(name.startswith(prefix) for prefix in REWARD_ONLY_TASK_PREFIXES)


def submission_present(trial_path: Path) -> bool:
    """Whether any declared submission artifact was collected for a trial."""
    for root in trial_path.glob("jobs/*/*/artifacts/submission"):
        if any(path.is_file() for path in root.rglob("*")):
            return True
    return False
