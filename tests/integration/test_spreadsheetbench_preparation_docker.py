"""Opt-in generated-task checks with real data and scripted agents, never model APIs.

SSB_V2_DATASET=/path/to/raw RUN_DOCKER_TESTS=1 pytest -q <this file>
Optional SSB_ADAPTER_VALIDATION_OUTPUT retains generated tasks and job evidence.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pytest
from agent_research.benchmarks.adapters.spreadsheetbench_v2.adapter import SpreadsheetBenchV2Adapter
from agent_research.common.paths import ROOT

pytestmark = [pytest.mark.docker, pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_TESTS") != "1" or not os.environ.get("SSB_V2_DATASET"),
    reason="requires RUN_DOCKER_TESTS=1, SSB_V2_DATASET, Docker and the shared image")]


@pytest.fixture(scope="module")
def generated_tasks(tmp_path_factory):
    raw = Path(os.environ["SSB_V2_DATASET"])
    parent = Path(os.environ["SSB_ADAPTER_VALIDATION_OUTPUT"]) if os.environ.get("SSB_ADAPTER_VALIDATION_OUTPUT") else tmp_path_factory.mktemp("adapter-docker")
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ("generated-" + uuid.uuid4().hex[:8])
    records = json.loads((raw / "Debugging/dataset.json").read_text())
    color = next(r["id"] for r in records if "Color" in r["spreadsheet_path"])
    manifest = SpreadsheetBenchV2Adapter(output, raw, task_ids=[
        "Debugging/09_02", "Debugging/" + color, "Financial_Model/01_01", "Template/01_01"]).run()
    return output, {t["source_id"]: output / t["directory"] for t in manifest["tasks"]}, parent


@pytest.mark.parametrize("mode", ["formula", "color", "financial", "template", "nop"])
def test_generated_oracle_and_nop(generated_tasks, mode):
    output, tasks, parent = generated_tasks
    if mode in ("formula", "nop"):
        task = tasks["Debugging/09_02"]
    elif mode == "color":
        task = next(v for k, v in tasks.items() if k.startswith("Debugging/") and k != "Debugging/09_02")
    else:
        task = tasks[{"financial": "Financial_Model/01_01", "template": "Template/01_01"}[mode]]
    job = "adapter-" + mode + "-" + uuid.uuid4().hex[:8]
    result = subprocess.run([str(ROOT / ".venv/bin/harbor"), "run", "-p", str(task),
                             "-a", "nop" if mode == "nop" else "oracle",
                             "--jobs-dir", str(parent / "jobs"), "--job-name", job],
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    (parent / (job + ".log")).write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    trials = list((parent / "jobs" / job).glob("*/result.json"))
    assert len(trials) == 1
    trial = json.loads(trials[0].read_text())
    assert trial["exception_info"] is None
    rewards = trial["verifier_result"]["rewards"]
    assert set(rewards) == {"reward", "regression_accuracy", "modification_accuracy"}
    assert rewards["reward"] == (0 if mode == "nop" else 1)


@pytest.mark.parametrize("profile", ["mini_swe", "micro_spreadsheetbench"])
def test_generated_task_scripted_harness(generated_tasks, profile):
    _, tasks, parent = generated_tasks
    output = parent / (profile + "-" + uuid.uuid4().hex[:8])
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_harbor_task.py"),
        "--task", str(tasks["Debugging/09_02"]), "--smoke", "--output", str(output),
        "--agent-config", str(ROOT / "configs/agents" / (profile + ".yaml")),
        "--model-config", str(ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")],
        cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    trials = list(output.glob("jobs/*/*/result.json"))
    assert len(trials) == 1
    trial_dir = trials[0].parent
    trial = json.loads(trials[0].read_text())
    assert trial["exception_info"] is None
    assert set(trial["verifier_result"]["rewards"]) == {"reward", "regression_accuracy", "modification_accuracy"}
    assert list((trial_dir / "artifacts/workbooks").glob("*.xlsx"))
    assert (trial_dir / "agent/trajectory.json").is_file()
    assert (trial_dir / "agent/metrics.json").is_file()
    assert json.loads((output / "run_protocol.json").read_text())["engineering_smoke"]
    assert json.loads((output / "summary.json").read_text())["metrics"]
