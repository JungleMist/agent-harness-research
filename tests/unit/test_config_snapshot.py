import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_research.agents.mini_swe.adapter import ROOT, MiniSweAdapter
from agent_research.common.config_snapshot import save_batch_snapshot
from agent_research.benchmarks import harbor_dataset


@pytest.mark.parametrize("profile", ["mini_swe_harbor", "spreadsheetbench_swe"])
def test_effective_snapshot_has_all_profiles_and_no_credential_or_default_fallback(tmp_path, monkeypatch, profile):
    adapter = MiniSweAdapter(ROOT / f"configs/agents/{profile}.yaml")
    initial_cost_policy = adapter.resolve_cost_tracking(None)
    snapshot, env = save_batch_snapshot(adapter.config, tmp_path, model="provider/test", steps=9,
        wall=77, command_timeout=11, resolved={"name": "provider/test", "base_url": None, "api_key": "snapshot-test-secret"})
    raw = snapshot.read_text()
    assert "snapshot-test-secret" not in raw
    assert not list(tmp_path.rglob("*.lock*"))
    monkeypatch.setattr("agent_research.common.config.DEFAULT_MODEL_CONFIG", tmp_path / "missing-model.yaml")
    monkeypatch.setattr("agent_research.common.config.DEFAULT_PROMPT_CONFIG", tmp_path / "missing-prompt.yaml")
    # Source profiles may disappear; all prompts/model settings must be inline.
    for name, value in env.items():
        if name.startswith("AGENT_RESEARCH_BATCH_KEY_"):
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://changed.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "changed-secret")
    monkeypatch.setenv("MSWEA_COST_TRACKING", "ignore_errors")
    loaded = MiniSweAdapter(snapshot)
    assert loaded.resolve_model_config() == {"name": "provider/test", "base_url": None, "api_key": "snapshot-test-secret"}
    assert loaded.config["agent"]["system_template"] == adapter.config["agent"]["system_template"]
    assert loaded.config["agent"]["step_limit"] == 9
    assert loaded.config["agent"]["wall_time_limit_seconds"] == 77
    assert loaded.config["agent"]["command_timeout_seconds"] == 11
    assert loaded.resolve_cost_tracking(None) == initial_cost_policy
    assert all(v["path"] == str(snapshot) for v in loaded.config_sources.values())


def test_explicit_empty_snapshot_credentials_do_not_fall_back(tmp_path, monkeypatch):
    adapter = MiniSweAdapter()
    snapshot, _ = save_batch_snapshot(adapter.config, tmp_path, model="provider/test", steps=9, wall=77, command_timeout=11,
                                      resolved={"name": "provider/test", "base_url": None, "api_key": None})
    monkeypatch.setenv("OPENAI_API_KEY", "late-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://late.invalid")
    assert MiniSweAdapter(snapshot).resolve_model_config() == {"name": "provider/test", "base_url": None, "api_key": None}


def test_later_tasks_use_initial_snapshot_after_source_changes(tmp_path, monkeypatch):
    sources = tmp_path / "profiles"; sources.mkdir()
    agent = sources / "agent.yaml"; model = sources / "model.yaml"; prompt = sources / "prompt.yaml"
    agent.write_text(yaml.safe_dump({"agent": {"step_limit": 7}, "environment": {"timeout": 13}}))
    model.write_text(yaml.safe_dump({"model": {"name": "before/model", "base_url": "http://before.invalid", "api_key": "test-secret"}}))
    prompt.write_text(yaml.safe_dump({"prompts": {"system_template": "before system", "instance_template": "{{ task }}"}}))
    dataset = tmp_path / "dataset"
    for name in ("a", "b"):
        path = dataset / name
        (path / "environment").mkdir(parents=True); (path / "tests").mkdir()
        (path / "task.toml").write_text('[environment]\ndocker_image="unused:test"\n')
        (path / "instruction.md").write_text("offline")
        (path / "tests/test.sh").write_text("#!/bin/sh\n")
    calls = []
    async def launch(*command, **kwargs):
        snapshot = Path(command[command.index("--agent-config") + 1])
        assert "--model-config" not in command and "--prompt-config" not in command
        # Every dispatch receives the same complete config and initial secret.
        data = yaml.safe_load(snapshot.read_text())
        key_name = data["model"]["api_key"][2:-1]
        assert kwargs["env"][key_name] == "test-secret"
        assert data["model"]["base_url"] == "http://before.invalid"
        assert data["agent"]["system_template"] == "before system"
        calls.append(snapshot)
        for path in (agent, model, prompt):
            path.write_text("changed: invalid\n")
        stream = asyncio.StreamReader(); stream.feed_eof()
        destination = Path(command[command.index("--output") + 1])
        async def wait():
            trial = destination / "jobs/job/trial"; trial.mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"score": 1}}}))
            (destination / "run_protocol.json").write_text('{"run_status":"completed"}')
            return 0
        return SimpleNamespace(stdout=stream, wait=wait)
    monkeypatch.setattr(harbor_dataset.asyncio, "create_subprocess_exec", launch)
    output = tmp_path / "output"
    summary = asyncio.run(harbor_dataset.run_dataset(dataset, output, workers=1,
        agent_config=agent, model_config=model, prompt_config=prompt))
    assert summary["completed"] == 2
    assert calls == [output / "config_snapshot/effective.yaml"] * 2
    assert "test-secret" not in (output / "config_snapshot/effective.yaml").read_text()
    assert json.loads((output / "batch_config.json").read_text())["config_snapshot"] == str(calls[0])


def test_snapshot_children_do_not_reload_dotenv(tmp_path, monkeypatch):
    adapter = MiniSweAdapter()
    snapshot, env = save_batch_snapshot(adapter.config, tmp_path, model="test/model", steps=3, wall=10, command_timeout=5)
    monkeypatch.setenv("AGENT_RESEARCH_BATCH_SNAPSHOT", env["AGENT_RESEARCH_BATCH_SNAPSHOT"])
    def forbidden(*args, **kwargs):
        raise AssertionError("child must not reload project .env")
    monkeypatch.setattr("agent_research.agents.mini_swe.adapter.load_dotenv", forbidden)
    loaded = MiniSweAdapter(snapshot)
    assert loaded.config["model"]["resolved"] is True
