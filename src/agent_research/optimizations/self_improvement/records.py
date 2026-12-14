"""Turn a Harbor batch output into RSI trajectory records (ATIF file + task metadata)."""
import tomllib

from rsi import TrajectoryRecord
from rsi.store import read_json, write_json

from agent_research.common.trajectory import summarize_trajectories

# Scored model failures: the verifier did not run, but the reward is assigned to the model.
MODEL_FAILURES = {"RepeatedFormatError", "AgentTimeoutError"}


def category(task):
    return tomllib.loads((task / "task.toml").read_text()).get("metadata", {}).get("category")


def records_from_run(run, dataset, task_ids, *, smoke, id_prefix=""):
    """Return (batch_config, records) for one batch whose tasks must equal ``task_ids``."""
    batch = read_json(run / "batch_config.json")
    if (batch["engineering_smoke"] is not smoke
            or set(batch["task_paths"]) != {str(dataset / name) for name in task_ids}):
        raise ValueError("Corpus does not match the selected train split")
    index = summarize_trajectories(run)
    if {item["task"] for item in index["tasks"]} != set(task_ids):
        raise ValueError("Unexpected task IDs in train export")
    records = []
    for item in index["tasks"]:
        task = item["task"]
        exported = read_json(run / "trajectories" / item["file"])
        status = exported.get("status") or {}
        for n, attempt in enumerate(exported["attempts"], 1):
            reward = (attempt.get("rewards") or {}).get("reward")
            model_failure = (status.get("model_failure") in MODEL_FAILURES
                             and status.get("trial") == attempt["trial"])
            if model_failure:
                reward = status["rewards"]["reward"]
            outcome = ("infrastructure_error"
                       if (attempt["exception_info"] and not model_failure) or status.get("status") == "error"
                       else "passed" if reward == 1 else "failed" if reward == 0 else "unscored")
            atif = run / attempt["source_trajectory"] if attempt["format"] == "atif" else None
            records.append(TrajectoryRecord(
                id=f"{id_prefix}{task}:{n}", task=task, category=category(dataset / task), outcome=outcome,
                reward=reward, atif=atif, model_failure=status["model_failure"] if model_failure else None,
                metadata={"reward_source": "model_failure" if model_failure else "verifier",
                          "source": attempt["source_trajectory"],
                          "issues": attempt["issues"] + exported["issues"]}))
    return batch, records


def validate_observer_subject(batch, harness, llm, output, *, external=False):
    """Validate execution identities; file paths/hashes are provenance, never run locks.

    The corpus is always this cell's own trajectories. Without an ``external`` RSI model the
    observer is the subject's model; with one it may differ, but the source batch must still
    come from the configured subject.
    """
    if batch["composition"]["harness"] != harness.manifest.name:
        raise ValueError("Observer harness does not match source batch")
    if external:
        subject = harness.resolve_model_config()["name"]
        if batch["model"] != subject:
            raise ValueError(f"Source batch model {batch['model']!r} does not match subject {subject!r}")
    elif batch["model"] != llm.model:
        raise ValueError(f"Observer model {llm.model!r} does not match source batch {batch['model']!r}")
    write_json(output / "observer_provenance.json", {
        "model": llm.model, "subject_model": batch["model"], "external_rsi_model": external,
        "harness": harness.manifest.name,
        "source_config_sources": batch.get("config_sources", {}),
        "observer_config_sources": harness.config_sources,
        "source_metadata_changed": batch.get("config_sources", {}) != harness.config_sources,
    })
