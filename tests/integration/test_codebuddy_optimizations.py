"""Exercise the optimizer snapshots and the actual CodeBuddy/Harbor boundary separately."""

import asyncio
import json
import os
import subprocess
import sys

import pytest

from agent_research.agents.registry import load_adapter
from agent_research.common.config import extension_options
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context import runner as gepa_runner
from agent_research.optimizations.skillopt_context import runner as skillopt_runner

DATASET = ROOT / "datasets/mini-dataset"
TASK = "debugging-01-02"


@pytest.fixture(scope="module", params=["gepa", "skillopt"])
def experiment(request, tmp_path_factory):
    method = request.param
    output = tmp_path_factory.mktemp(method) / "experiment"
    command = [
        sys.executable, str(ROOT / f"scripts/run_{method}_experiment.py"), "--smoke",
        "--experiment-config", str(ROOT / f"configs/experiments/{method}_v1_codebuddy.yaml"),
        "--dataset", str(DATASET), "--output", str(output), "--seed-preset", "standard",
    ]
    subprocess.run(command, check=True)
    return method, output


def profiles(method, output):
    snapshot = output / "config_snapshot"
    seed = output / "seed_42"
    if method == "gepa":
        for arm in ("A", "B"):
            yield arm, snapshot / f"{arm}.yaml", {"gepa_candidate": seed / arm / "search/locked_candidate.json"}
    else:
        yield "skillopt", snapshot / "agent.yaml", {"skillopt_skill": seed / "best_skill.md"}


def test_codebuddy_optimizer_snapshots(experiment):
    method, output = experiment
    assert (output / "seed_42/paired_report.json").is_file()
    for arm, profile, artifact in profiles(method, output):
        adapter = load_adapter(profile)
        assert adapter.manifest.name == "codebuddy"
        assert extension_options(adapter.config, "context_management")["context_compaction"]["enabled"]
        assert extension_options(adapter.config, method + "_context")["seed_preset"] == "standard"
        if method == "gepa":
            meta = gepa_runner.apply_candidate(adapter.config, artifact["gepa_candidate"])
            assert meta["trigger"] == {"A": "after_first_view_xlsx", "B": "after_first_bash"}[arm]
        else:
            meta = skillopt_runner.apply_skill(adapter.config, artifact["skillopt_skill"])
            assert meta["placement"] == "system"


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="needs CodeBuddy runtime and task image")
def test_codebuddy_optimizer_artifacts_through_harbor(experiment, tmp_path):
    from agent_research.benchmarks.harbor_dataset import run_dataset

    method, output = experiment
    for arm, profile, artifact in profiles(method, output):
        batch = tmp_path / arm
        summary = asyncio.run(run_dataset(DATASET, batch, task_names=[TASK], agent_config=profile,
                                          smoke=True, wall=150, **artifact))
        assert summary["completed"] == 1
        task = batch / "tasks" / TASK
        protocol = json.loads((task / "run_protocol.json").read_text())
        assert protocol["engineering_smoke"] and protocol["harness"] == "codebuddy"
        native_path, = task.glob("jobs/*/*/agent/codebuddy.trajectory.json")
        native = json.loads(native_path.read_text())
        info = native["info"]
        assert info["exit_status"] == "Submitted"
        results = [m for m in native["messages"] if m["role"] == "tool"]
        assert [m["extra"]["returncode"] for m in results] == [0] * 6
        assert "Sheets: [" in results[0]["content"] and "Data range:" in results[1]["content"]
        assert "<state_reminder>" not in str(results)
        ext = method + "_context"
        atif = json.loads((native_path.parent / "trajectory.json").read_text())
        assert atif["extra"][ext] == info[ext]
        log = info[ext]["exposure_log"]
        requests = info["context_management"]["context_requests"]
        assert len(log) == 6
        assert [x["messages_sha256"] for x in log] == [x["messages_sha256"] for x in requests]
        runner = gepa_runner if method == "gepa" else skillopt_runner
        row = runner.summary_record(DATASET, batch, summary["tasks"][0], "Debugging")
        assert row.score.delivery == "delivered" and row.score.exposure_measured
        assert {"tool": "bash", "operations": ["mkdir", "cp"]} in row.actions
        if method == "gepa":
            hits = [x["call_index"] for x in log if x["slots"]["turn_state_reminder"]["exposed"]]
            assert hits == [2 if arm == "A" else 4]
            assert "turn_state_reminder" in row.score.exposed_slots
        else:
            assert info[ext]["skill_sha256"] == protocol["skillopt_skill"]["sha256"]
            assert row.score.skill_exposed and row.score.surviving_ratio == 1


def test_ssb_final_eval_respects_codebuddy_profiles(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test": [TASK], "tasks": {TASK: {"category": "Debugging", "cluster_id": "c"}}}))
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"view": {"mechanism": "A"}, "shell": {"mechanism": "B"}}))
    output = tmp_path / "final"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/run_gepa_final_eval.py"), "--dataset", "ssb2",
        "--experiment-config", str(ROOT / "configs/experiments/gepa_v1_codebuddy.yaml"),
        "--dataset-root", str(DATASET), "--split-file", str(split), "--arms", str(arms),
        "--output", str(output), "--execute", "--smoke",
    ], check=True)
    for arm in ("A", "B"):
        adapter = load_adapter(output / f"config_snapshot/{arm}.yaml")
        assert adapter.manifest.name == "codebuddy"
    assert not (output / "config_snapshot/R.yaml").exists()
