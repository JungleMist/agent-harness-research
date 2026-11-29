import asyncio
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import uuid

import pytest
from agent_research.agents.mini_swe.adapter import ROOT
from agent_research.benchmarks import harbor_dataset as dataset_runner
from agent_research.common.trajectory import summarize_trajectories


def task_directory(dataset, name):
    task = dataset / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text('[environment]\ndocker_image="unused/offline:test"\n')
    (task / "instruction.md").write_text("Test task")
    (task / "tests/test.sh").write_text("#!/bin/sh\n")
    return task


@pytest.mark.parametrize("script", ["run_benchmark.py"])
def test_dataset_cli_preview_preserves_config_overrides_and_creates_no_output(tmp_path, script):
    dataset = tmp_path / "dataset with spaces"
    task_directory(dataset, "a")
    task_directory(dataset, "b")
    (dataset / "_shared_environment").mkdir()
    output = tmp_path / "new output"
    command = [sys.executable, str(ROOT / "scripts" / script), "--dataset", dataset.name,
               "--output", output.name, "--dry-run", "--workers", "2", "--model", "test/selected",
               "--steps", "7", "--wall-time", "45", "--command-timeout", "9",
               "--agent-config", str(ROOT / "configs/agents/spreadsheetbench_swe.yaml"),
               "--model-config", str(ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    config = json.loads(result.stdout)
    assert config["dataset"] == str(dataset) and config["tasks"] == 2
    assert config["model"] == "test/selected" and config["workers"] == 2
    assert (config["steps"], config["wall_time"], config["command_timeout"]) == (7, 45, 9)
    assert config["config_sources"]["prompts"]["path"].endswith("spreadsheetbench_swe.yaml")
    assert config["output"] == str(output) and not output.exists()
    auto = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--dataset", str(dataset),
                           "--dry-run", "--model", "test/selected"], capture_output=True, text=True, timeout=30)
    assert auto.returncode == 0, auto.stdout + auto.stderr
    path = Path(json.loads(auto.stdout)["output"])
    assert path.parent == ROOT / "results"
    assert re.fullmatch(r"dataset-with-spaces_mini_swe_harbor_test-selected_\d{12}", path.name)
    assert not path.exists()


@pytest.mark.parametrize("script,arguments", [
    ("run_benchmark.py", ["--smoke", "--dataset", "data"]),
    ("run_harbor_task.py", ["--task", "task", "--dataset", "data"]),
    ("run_benchmark.py", ["--dataset", "data", "--workers", "0"]),
    ("run_harbor_task.py", ["--task", "task", "--dry-run"]),
])
def test_dataset_cli_rejects_conflicting_modes(script, arguments):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *arguments],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2


def test_invalid_dataset_fails_before_creating_results(tmp_path):
    empty = tmp_path / "empty"; empty.mkdir()
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="No Harbor task"):
        asyncio.run(dataset_runner.run_dataset(empty, output))
    task_directory(empty, "invalid").joinpath("task.toml").write_text("not valid toml")
    with pytest.raises(ValueError, match="Invalid Harbor task"):
        asyncio.run(dataset_runner.run_dataset(empty, output))
    assert not output.exists()


@pytest.mark.parametrize("failure", ["launcher", "exception", "missing", "invalid_reward", "status_write"])
def test_dataset_continues_after_errors_preserves_named_rewards_and_limits_concurrency(tmp_path, monkeypatch, failure):
    dataset = tmp_path / "dataset"
    for name in ("a", "b", "c", "d"):
        task_directory(dataset, name)
    calls = []; active = 0; peak = 0

    async def launch(*command, **kwargs):
        nonlocal active, peak
        active += 1; peak = max(peak, active)
        calls.append(command)
        destination = Path(command[command.index("--output") + 1])
        task = Path(command[command.index("--task") + 1])
        async def wait():
            nonlocal active
            await asyncio.sleep(0.01)
            active -= 1
            if task.name == "a" and failure == "launcher":
                return 3
            trial = destination / "jobs/job" / (task.name + "__trial")
            trial.mkdir(parents=True)
            if task.name == "a" and failure == "missing":
                return 0
            rewards = {"score": 0.25, "custom_metric": -2.0} if task.name != "d" else {"score": 0.0}
            if task.name == "a" and failure == "invalid_reward":
                rewards = {"score": "broken"}
            result = {"task_name": task.name, "exception_info":
                      {"exception_message": "test error"} if task.name == "a" and failure == "exception" else None,
                      "verifier_result": {"rewards": rewards}}
            (trial / "result.json").write_text(json.dumps(result))
            (destination / "run_protocol.json").write_text(json.dumps({"run_status": "completed"}))
            return 0
        stream = asyncio.StreamReader()
        stream.feed_data(f"child output {task.name}\n".encode())
        stream.feed_eof()
        return SimpleNamespace(wait=wait, stdout=stream, returncode=None)

    monkeypatch.setattr(dataset_runner.asyncio, "create_subprocess_exec", launch)
    if failure == "status_write":
        original_write = Path.write_text
        def write_status(path, *args, **kwargs):
            if path.name == "status.json" and path.parent.name == "a":
                raise OSError("test status write error")
            return original_write(path, *args, **kwargs)
        monkeypatch.setattr(Path, "write_text", write_status)
    output = tmp_path / "output"
    result = asyncio.run(dataset_runner.run_dataset(dataset, output, model="offline/model", workers=2))
    assert len(calls) == 4 and peak == 2
    assert (result["total"], result["completed"], result["errors"]) == (4, 3, 1)
    assert result["reward_metrics"]["score"] == {"mean": 0.5 / 3, "scored_tasks": 3}
    assert result["reward_metrics"]["custom_metric"] == {"mean": -2.0, "scored_tasks": 2}
    assert result["tasks"][-1]["rewards"] == {"score": 0.0}
    assert not result["complete_without_infrastructure_errors"]
    assert (output / "error_tasks.txt").read_text() == "a\n"
    log = (output / "run.log").read_text()
    assert "TASK_START task=a" in log and "TASK_END task=d" in log
    assert "[a] child output a" in log and "SUMMARY total=4 completed=3 errors=1" in log
    assert (output / "tasks/a/run.log").read_text() == "child output a\n"
    assert len(summarize_trajectories(output)["tasks"]) == 4
    for command in calls:
        assert command[command.index("--model") + 1] == "offline/model"
        assert Path(command[command.index("--agent-config") + 1]) == output / "config_snapshot/effective.yaml"
        assert "--model-config" not in command and "--prompt-config" not in command
    with pytest.raises(FileExistsError, match="specify --output"):
        asyncio.run(dataset_runner.run_dataset(dataset, output, model="offline/model"))
    assert len(calls) == 4


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="opt-in real Docker trial")
def test_dataset_cli_real_docker_smoke(tmp_path):
    import yaml
    spec = importlib.util.spec_from_file_location("dataset_smoke_source", ROOT / "scripts/run_benchmark.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    config = yaml.safe_load((ROOT / "configs/experiments/baseline.yaml").read_text())
    dataset = tmp_path / "smoke-dataset"
    runner.create_smoke_task(dataset / "case-one", config["docker_image"])
    output = ROOT / "results" / ("pytest-harbor-dataset-" + uuid.uuid4().hex[:8])
    # Scripted dataset mode remains an internal engineering check. The public
    # benchmark CLI keeps --dataset and generated --smoke mutually exclusive.
    result = asyncio.run(dataset_runner.run_dataset(dataset, output, smoke=True))
    assert result["completed"] == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["engineering_smoke"] and summary["completed"] == 1 and summary["errors"] == 0
    snapshot = output / "config_snapshot/effective.yaml"
    assert snapshot.is_file()
    protocol = json.loads((output / "tasks/case-one/run_protocol.json").read_text())
    assert all(item["path"] == str(snapshot) for item in protocol["config_sources"].values())
    metrics = summary["tasks"][0]["metrics"]
    assert metrics["rounds"] == metrics["model_calls"] == metrics["tool_calls"] == 3
    assert metrics["input_tokens"] == metrics["output_tokens"] == 0
    assert metrics["elapsed_seconds"] > 0
    assert summary["metrics"]["tool_calls"] == 3
    assert summary["metrics"]["coverage"]["input_tokens"] == 1
    assert summary["reward_metrics"]["reward"] == {"mean": 1.0, "scored_tasks": 1}
    raw = (output / "tasks/case-one/run.log").read_text()
    assert '"trial":' in raw and '"reward": 1.0' in raw
    assert "HEARTBEAT" not in raw and "RUN_START" not in raw and "phase=" not in raw
    assert not (output / "tasks/case-one/launcher.log").exists()
    root_log = (output / "run.log").read_text()
    assert all(re.match(r"^\[\d{4}-\d{2}-\d{2}T", line) for line in root_log.splitlines())
    assert "[case-one]" in root_log and "HEARTBEAT" not in root_log
    traces = summarize_trajectories(output)
    assert traces["task_count"] == traces["trajectory_count"] == 1


def test_dataset_streams_child_output_before_child_finishes(tmp_path, monkeypatch, capsys):
    """Use a real pipe and gate the child until its output reaches the root log."""
    dataset = tmp_path / "dataset"
    task_directory(dataset, "live")
    output = tmp_path / "output"
    release = tmp_path / "release"
    real_launch = asyncio.create_subprocess_exec
    child = '''import json, sys, time
from pathlib import Path
output, release = map(Path, sys.argv[1:])
print("实时 child is ready", flush=True)
while not release.exists():
    time.sleep(0.01)
trial = output / "jobs/job/live__trial"
trial.mkdir(parents=True)
(trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"score": 0.0}}}))
(output / "run_protocol.json").write_text(json.dumps({"run_status": "completed"}))
'''

    async def launch(*command, **kwargs):
        destination = command[command.index("--output") + 1]
        return await real_launch(sys.executable, "-u", "-c", child, destination, str(release), **kwargs)

    monkeypatch.setattr(dataset_runner.asyncio, "create_subprocess_exec", launch)

    async def exercise():
        task = asyncio.create_task(dataset_runner.run_dataset(dataset, output, model="offline/model"))
        try:
            async with asyncio.timeout(10):
                while True:
                    path = output / "run.log"
                    text = path.read_text() if path.exists() else ""
                    if "[live] 实时 child is ready" in text:
                        break
                    await asyncio.sleep(0.01)
            assert not task.done()
            assert "[live] 实时 child is ready" in capsys.readouterr().err
            assert (output / "tasks/live/run.log").read_text() == "实时 child is ready\n"
            assert not (output / "tasks/live/launcher.log").exists()
            assert "HEARTBEAT" not in text
            assert all(re.match(r"^\[\d{4}-\d{2}-\d{2}T", line) for line in text.splitlines())
            release.touch()
            result = await task
            assert result["completed"] == 1 and result["errors"] == 0
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("arguments", [
    ["--dataset", "data"],
    ["--task", "task", "--dataset", "data"],
    ["--task", "task", "--workers", "2"],
    ["--task", "task", "--dry-run"],
    ["--smoke"],
])
def test_single_task_cli_rejects_dataset_options_and_requires_task(tmp_path, arguments):
    output = tmp_path / "unused-output"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_harbor_task.py"),
                             *arguments, "--output", str(output)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert not output.exists()


def test_single_task_help_has_no_dataset_options():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_harbor_task.py"), "--help"],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    assert "--task" in result.stdout and "--smoke" in result.stdout
    assert all(flag not in result.stdout for flag in ("--dataset", "--workers", "--dry-run"))


@pytest.mark.parametrize("failure", ["RepeatedFormatError", "AgentTimeoutError"])
def test_agent_failure_is_scored_and_available_to_l1(tmp_path, monkeypatch, failure):
    from rsi import build_evidence
    from agent_research.optimizations.self_improvement.records import records_from_run

    dataset = tmp_path / "dataset"
    task_directory(dataset, "format-failure")
    task_directory(dataset, "graded")

    async def launch(*command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        trial = output / "jobs/job/trial"
        trial.mkdir(parents=True)
        bad = output.name == "format-failure"
        record = {"trial_name": "trial", "task_name": output.name, "agent_result": {"metadata": {
            "exit_status": "RepeatedFormatError" if bad else "Submitted"}},
            "exception_info": {"exception_type": "RuntimeError",
                               "exception_message": "mini-SWE-agent exited with RepeatedFormatError"} if bad else None,
            "verifier_result": None if bad else {"rewards": {"reward": 1, "modification_accuracy": 1}}}
        if bad and failure == "AgentTimeoutError":
            record["agent_result"] = None
            record["exception_info"] = {"exception_type": failure}
            record["verifier_result"] = {"rewards": {"reward": 1, "modification_accuracy": 0.25}}
        (trial / "result.json").write_text(json.dumps(record))
        (trial / "trajectory.json").write_text('{"steps":[{"source":"agent","message":"attempt"}]}')
        (output / "run_protocol.json").write_text('{"run_status":"completed"}')
        stream = asyncio.StreamReader()
        stream.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=stream, wait=wait)

    monkeypatch.setattr(dataset_runner.asyncio, "create_subprocess_exec", launch)
    output = tmp_path / "run"
    result = asyncio.run(dataset_runner.run_dataset(dataset, output, smoke=True))
    assert result["errors"] == 0 and result["completed"] == 2
    assert result["reward_metrics"]["reward"] == {"mean": 0.5, "scored_tasks": 2}
    assert result["reward_metrics"]["modification_accuracy"]["scored_tasks"] == (2 if failure == "AgentTimeoutError" else 1)
    if failure == "AgentTimeoutError":
        task = next(item for item in result["tasks"] if item["task"] == "format-failure")
        assert task["verifier_rewards"]["reward"] == 1
        assert task["rewards"] == {"reward": 0, "modification_accuracy": 0.25}
    _, records = records_from_run(output, dataset, {"format-failure", "graded"}, smoke=True)
    evidence = build_evidence(records, max_excerpts=8, max_excerpt_chars=900)
    failed = next(item for item in evidence.signals if item["task"] == "format-failure")
    assert (failed["outcome"], failed["reward"], failed["reward_source"]) == ("failed", 0, "model_failure")
    assert any(item["task"] == "format-failure" for item in evidence.selected)


def test_timeout_without_verifier_reward_is_still_an_error():
    with pytest.raises(ValueError, match="verifier did not return valid rewards"):
        dataset_runner.agent_timeout_score({"exception_info": {"exception_type": "AgentTimeoutError"}})
