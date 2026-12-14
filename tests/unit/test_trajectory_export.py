import json
import subprocess
from pathlib import Path

import pytest

from agent_research.common.trajectory import summarize_trajectories
from agent_research.agents.mini_swe.adapter import ROOT


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_trial(path, task="dataset/task", trajectory=True, reward=0.75):
    put(path / "result.json", {
        "task_name": task, "trial_name": path.name,
        "verifier_result": {"rewards": {"reward": reward, "modification_accuracy": 0.8}},
        "agent_result": {"n_input_tokens": 42}, "exception_info": None,
    })
    if trajectory:
        put(path / "agent/trajectory.json", {
            "schema_version": "ATIF-v1.7", "steps": [{"step_id": 1, "message": "原始内容"}],
        })
    return path


def load_task(root, index, task):
    entry = next(t for t in index["tasks"] if t["task"] == task)
    return json.loads((root / "trajectories" / entry["file"]).read_text())


def test_batch_preserves_attempts_rewards_and_unstarted_tasks(tmp_path):
    root = tmp_path / "run with spaces"
    a = make_trial(root / "tasks/one/jobs/job1/one__a")
    make_trial(root / "tasks/one/jobs/job2/one__b", reward=0)
    make_trial(root / "tasks/broken/jobs/job/broken__x", trajectory=False)
    put(root / "tasks/one/status.json", {"status": "failed"})
    (root / "tasks.nul").write_bytes(b"/deleted/dataset/one\0/deleted/dataset/broken\0/deleted/dataset/not-started\0")
    original = (a / "agent/trajectory.json").read_bytes()
    index = summarize_trajectories(root)
    assert (index["task_count"], index["trial_count"], index["trajectory_count"]) == (3, 3, 2)
    task = load_task(root, index, "one")
    assert len(task["attempts"]) == 2
    assert task["attempts"][0]["rewards"] == {"reward": 0.75, "modification_accuracy": 0.8}
    assert task["attempts"][0]["trajectory"]["steps"][0]["message"] == "原始内容"
    assert load_task(root, index, "broken")["attempts"][0]["trajectory"] is None
    assert load_task(root, index, "not-started")["attempts"] == []
    assert (a / "agent/trajectory.json").read_bytes() == original
    assert summarize_trajectories(root) == index


def test_corrupt_atif_falls_back_to_native_and_keeps_exception(tmp_path):
    trial = make_trial(tmp_path / "job/task__a", trajectory=False)
    (trial / "agent").mkdir()
    (trial / "agent/trajectory.json").write_text("broken json")
    put(trial / "agent/mini-swe-agent.trajectory.json", {"messages": [{"role": "assistant", "content": "partial"}], "info": {"exit_status": "TimeExceeded"}})
    result = json.loads((trial / "result.json").read_text())
    result["exception_info"] = {"exception_type": "TimeoutError"}
    put(trial / "result.json", result)
    index = summarize_trajectories(tmp_path)
    attempt = load_task(tmp_path, index, "dataset/task")["attempts"][0]
    assert attempt["format"] == "mini-swe-agent"
    assert attempt["issues"] and attempt["exception_info"]["exception_type"] == "TimeoutError"
    assert attempt["source_trajectory"].endswith("mini-swe-agent.trajectory.json")


def test_unfinished_trial_discovered_from_config(tmp_path):
    trial = tmp_path / "jobs/job/task__partial"
    put(trial / "config.json", {"task": {"path": "/missing/dataset/task"}})
    put(trial / "agent/trajectory.json", {"steps": []})
    index = summarize_trajectories(tmp_path)
    attempt = load_task(tmp_path, index, "task")["attempts"][0]
    assert attempt["rewards"] is None and attempt["issues"]
    assert index["trajectory_count"] == 1


def test_plain_harbor_job_groups_task_names_without_filename_collisions(tmp_path):
    make_trial(tmp_path / "task__a", task="a/task")
    make_trial(tmp_path / "task__b", task="b/task")
    make_trial(tmp_path / "task__c", task="a/task")
    make_trial(tmp_path / "unsafe__d", task="../../escape")
    index = summarize_trajectories(tmp_path)
    assert index["task_count"] == 3
    assert len(load_task(tmp_path, index, "a/task")["attempts"]) == 2
    assert len({t["file"] for t in index["tasks"]}) == 3
    assert all(Path(t["file"]).name == t["file"] for t in index["tasks"])


def test_missing_and_non_harbor_directories_fail_without_exports(tmp_path):
    for path in (tmp_path / "missing", tmp_path):
        with pytest.raises(ValueError):
            summarize_trajectories(path)
    assert not (tmp_path / "trajectories").exists()


def test_corrupt_result_and_no_trace_do_not_stop_other_tasks(tmp_path):
    trial = tmp_path / "bad__a"
    trial.mkdir()
    (trial / "result.json").write_text("{")
    make_trial(tmp_path / "good__b")
    index = summarize_trajectories(tmp_path)
    assert index["task_count"] == 2 and index["trajectory_count"] == 1
    assert load_task(tmp_path, index, "bad")["attempts"][0]["issues"]


@pytest.mark.parametrize("entry", ["scripts/export_trajectories.py", "src/agent_research/common/trajectory.py"])
def test_cli_entry_points(tmp_path, entry):
    make_trial(tmp_path / "task__a")
    result = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / entry), "--output", str(tmp_path)],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "trajectories/index.json").read_text())["task_count"] == 1


def test_module_cli_supports_a_trial_directory_without_dataset_access(tmp_path):
    trial = make_trial(tmp_path / "renamed-trial", task="dataset/task")
    result = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "agent_research.common.trajectory",
                             "--output", str(trial)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    index = json.loads((trial / "trajectories/index.json").read_text())
    assert (index["task_count"], index["trial_count"], index["trajectory_count"]) == (1, 1, 1)
    task = load_task(trial, index, "dataset/task")
    assert task["attempts"][0]["source_trial"] == "."
    assert task["attempts"][0]["source_trajectory"] == "agent/trajectory.json"


def test_export_reads_metadata_once_and_releases_payloads_between_tasks(tmp_path, monkeypatch):
    import weakref
    from collections import Counter

    from agent_research.common import trajectory

    class Payload(dict):
        pass

    trials = [make_trial(tmp_path / name, task=task)
              for name, task in [("a__1", "first"), ("b__1", "second"), ("c__1", "first")]]
    for trial in trials:
        put(trial / "config.json", {"task": {"name": "unused"}})
    reads = Counter()
    first_payloads = []
    original = trajectory._read

    def track(path, issues):
        reads[path] += 1
        value = original(path, issues)
        if path.name == "trajectory.json":
            if path.parent.parent == trials[1]:
                assert len(first_payloads) == 2
                assert all(ref() is None for ref in first_payloads)
            else:
                value = Payload(value)
                first_payloads.append(weakref.ref(value))
        return value

    monkeypatch.setattr(trajectory, "_read", track)
    index = summarize_trajectories(tmp_path)
    for trial in trials:
        for name in ("config.json", "result.json", "agent/trajectory.json"):
            assert reads[trial / name] == 1
    assert [a["trial"] for a in load_task(tmp_path, index, "first")["attempts"]] == ["a__1", "c__1"]
