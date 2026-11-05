"""Environment configs pass through to Harbor unchanged; command timeout is an agent budget."""
import asyncio
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import yaml
from harbor.models.job.config import JobConfig
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig

from agent_research.benchmarks import harbor_dataset
from agent_research.benchmarks.harbor_environment import (DEFAULT_ENVIRONMENT_CONFIG, ENVIRONMENT_KEYS,
    SMOKE_ENVIRONMENT_CONFIG, describe, job_config, load_environment_config)
from agent_research.common.config import compose_config
from agent_research.common.paths import ROOT


def put(path, data):
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(("path", "former"), [
    (DEFAULT_ENVIRONMENT_CONFIG, JobConfig(environment=EnvironmentConfig(type="docker", delete=True),
        artifacts=[{"source": "/mnt/spreadsheet_output", "destination": "workbooks"}])),
    (SMOKE_ENVIRONMENT_CONFIG, JobConfig(environment=EnvironmentConfig(type="docker", delete=True),
        n_attempts=1, n_concurrent_trials=1)),
], ids=["task", "smoke"])
def test_default_files_equal_the_former_hard_coded_job_settings(path, former):
    config, source = load_environment_config(path)
    expected = former.model_dump(mode="json")
    assert describe(config) == {key: expected[key] for key in ENVIRONMENT_KEYS}
    assert source["path"] == str(path) and len(source["sha256"]) == 64


def test_any_harbor_environment_field_passes_through_unchanged(tmp_path):
    mount = {"type": "bind", "source": "/data", "target": "/mnt/data", "read_only": True}
    path = put(tmp_path / "env.yaml", {"environment": {"type": "docker", "delete": False, "override_cpus": 3,
        "mounts": [mount], "env": {"A": "1"}}, "retry": {"max_retries": 2}, "agent_timeout_multiplier": 1.5})
    config, _ = load_environment_config(path)
    job = job_config(config, job_name="j", jobs_dir=tmp_path / "jobs",
                     agents=[AgentConfig(import_path="x:Y")], tasks=[TaskConfig(path=tmp_path)])
    assert (job.environment.delete, job.environment.override_cpus, job.environment.env) == (False, 3, {"A": "1"})
    assert job.environment.mounts == [mount] and job.retry.max_retries == 2 and job.agent_timeout_multiplier == 1.5
    assert job.artifacts == [] and job.quiet and job.agents[0].import_path == "x:Y"


@pytest.mark.parametrize(("data", "match"), [
    ({"environment": {"type": "docker"}, "agents": []}, "chosen by the launcher"),
    ({"environment": {"type": "docker"}, "tasks": []}, "chosen by the launcher"),
    ({"environment": {"type": "docker"}, "verifier": {}}, "unsupported keys verifier"),
    ({"environment": {"type": "docker", "override_cpu": 2}}, "unknown Harbor fields environment.override_cpu"),
    ({"environment": {"type": "docker"}, "retry": {"max_retry": 1}}, "unknown Harbor fields retry.max_retry"),
    ({"environment": {"type": "docker"}, "artifacts": [{"source": "/a", "destinaton": "b"}]}, "artifacts\\[0\\].destinaton"),
    ({"environment": {"type": "not-a-backend"}}, "invalid Harbor environment config"),
    ({"environment": {"type": "docker"}, "artifacts": 3}, "invalid Harbor environment config"),
    ({"environment": {"type": "docker"}, "artifacts": {"source": "/a"}}, "invalid Harbor environment config"),
    ({"artifacts": []}, "requires an environment mapping"),
])
def test_invalid_files_fail_before_any_job(tmp_path, data, match):
    with pytest.raises(ValueError, match=match):
        load_environment_config(put(tmp_path / "env.yaml", data))


def agent_yaml(tmp_path, **agent):
    return put(tmp_path / "agent.yaml", {"agent": {"step_limit": 3, **agent}, "harness": {"name": "mini_swe"}})


def test_command_timeout_is_an_agent_budget_with_legacy_reading(tmp_path):
    assert compose_config(agent_yaml(tmp_path, command_timeout_seconds=17))[0]["agent"]["command_timeout_seconds"] == 17
    legacy = put(tmp_path / "legacy.yaml", {"agent": {"step_limit": 3}, "environment": {"timeout": 19}})
    config, _ = compose_config(legacy)
    assert config["agent"]["command_timeout_seconds"] == 19 and "environment" not in config
    same = put(tmp_path / "same.yaml", {"agent": {"command_timeout_seconds": 19}, "environment": {"timeout": 19}})
    assert compose_config(same)[0]["agent"]["command_timeout_seconds"] == 19
    assert "command_timeout_seconds" not in compose_config(put(tmp_path / "none.yaml", {"agent": {}}))[0]["agent"]


@pytest.mark.parametrize(("data", "match"), [
    ({"agent": {"command_timeout_seconds": 5}, "environment": {"timeout": 6}}, "conflicts"),
    ({"agent": {}, "environment": {"timeout": 6, "cwd": "/x"}}, "configs/environments/"),
    ({"agent": {"command_timeout_seconds": 0}}, "positive integer"),
    ({"agent": {"command_timeout_seconds": 1.5}}, "positive integer"),
])
def test_command_timeout_errors(tmp_path, data, match):
    with pytest.raises(ValueError, match=match):
        compose_config(put(tmp_path / "agent.yaml", data))


def test_upstream_loop_never_receives_the_command_timeout(tmp_path):
    from agent_research.agents.registry import load_adapter
    from agent_research.common.smoke import SMOKE_TASK
    adapter = load_adapter(ROOT / "configs/agents/mini_swe_harbor.yaml")
    _, data = adapter.run(SMOKE_TASK, workdir=tmp_path, output=tmp_path / "trace.json", smoke=True)
    assert "command_timeout_seconds" not in data["info"]["config"]["agent"]
    assert data["info"]["config"]["environment"]["timeout"] == 60


def dataset(tmp_path):
    for name in ("a", "b"):
        path = tmp_path / "dataset" / name
        (path / "environment").mkdir(parents=True); (path / "tests").mkdir()
        (path / "task.toml").write_text('[environment]\ndocker_image="unused:test"\n')
        (path / "instruction.md").write_text("offline")
        (path / "tests/test.sh").write_text("#!/bin/sh\n")
    return tmp_path / "dataset"


def test_dataset_children_use_the_initial_environment_snapshot(tmp_path, monkeypatch):
    profile = put(tmp_path / "env.yaml", {"environment": {"type": "docker", "delete": True, "override_cpus": 2}})
    received = []
    async def launch(*command, **kwargs):
        received.append(Path(command[command.index("--environment-config") + 1]))
        profile.write_text("changed: invalid\n")  # Later tasks must not see project profile changes.
        stream = asyncio.StreamReader(); stream.feed_eof()
        destination = Path(command[command.index("--output") + 1])
        async def wait():
            trial = destination / "jobs/job/trial"; trial.mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"score": 1}}}))
            (destination / "run_protocol.json").write_text('{"run_status":"completed"}')
            return 0
        return SimpleNamespace(stdout=stream, wait=wait)
    monkeypatch.setattr(harbor_dataset.asyncio, "create_subprocess_exec", launch)
    output = tmp_path / "out"
    summary = asyncio.run(harbor_dataset.run_dataset(dataset(tmp_path), output, smoke=True, environment_config=profile))
    snapshot = output / "config_snapshot/environment.yaml"
    assert summary["completed"] == 2 and received == [snapshot, snapshot]
    assert load_environment_config(snapshot)[0]["environment"]["override_cpus"] == 2
    batch = json.loads((output / "batch_config.json").read_text())
    assert batch["environment"]["environment"]["override_cpus"] == 2 and batch["environment_source"]["path"] == str(profile)


def test_dry_run_reports_environment_and_rejects_a_bad_file(tmp_path):
    tasks = dataset(tmp_path)
    preview = asyncio.run(harbor_dataset.run_dataset(tasks, tmp_path / "out", smoke=True, dry_run=True))
    assert preview["environment"]["artifacts"][0]["destination"] == "workbooks" and not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="chosen by the launcher"):
        asyncio.run(harbor_dataset.run_dataset(tasks, tmp_path / "out", smoke=True, dry_run=True,
            environment_config=put(tmp_path / "bad.yaml", {"environment": {"type": "docker"}, "agents": []})))


def test_only_the_harbor_binding_builds_job_or_environment_configs():
    src = ROOT / "src/agent_research"
    for path in [*src.rglob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        if path.name == "harbor_environment.py":
            continue
        text = path.read_text()
        assert not re.search(r"\b(JobConfig|EnvironmentConfig)\(", text), path
    for path in [*(src / "agents").rglob("*.py"), *(src / "common").glob("*.py")]:
        assert not re.search(r"^\s*(from|import) harbor\b", path.read_text(), re.M), path


def test_dataset_rejects_multiple_attempts_before_creating_output(tmp_path):
    tasks = dataset(tmp_path)
    profile = put(tmp_path / "env.yaml", {"environment": {"type": "docker"}, "n_attempts": 2})
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="require n_attempts=1"):
        asyncio.run(harbor_dataset.run_dataset(tasks, output, smoke=True, environment_config=profile))
    assert not output.exists()


def test_shell_dataset_rejects_multiple_attempts_before_dispatch(tmp_path):
    import subprocess
    tasks = dataset(tmp_path)
    profile = put(tmp_path / "env.yaml", {"environment": {"type": "docker"}, "n_attempts": 2})
    output = tmp_path / "out"
    result = subprocess.run(["bash", str(ROOT / "scripts/run_spreadsheetbench_full.sh"),
                             "--dataset", str(tasks), "--environment-config", str(profile),
                             "--output", str(output), "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "require n_attempts=1" in result.stderr
    assert not output.exists()
