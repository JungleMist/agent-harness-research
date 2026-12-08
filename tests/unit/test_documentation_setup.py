"""Documentation is selected by the environment profile, installed before inference."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from jinja2 import Template
from harbor.models.trial.config import AgentConfig, TaskConfig

from agent_research.benchmarks.harbor_environment import (
    describe, job_config, load_environment_config, save_environment_snapshot)
from agent_research.benchmarks.harbor_setup import inject_documentation, validate_setup


def profile(tmp_path):
    source = tmp_path / "docs"; source.mkdir()
    (source / "index.md").write_text("official documentation fixture")
    config = {"environment": {"type": "docker"}, "setup": {"documentation": {
        "enabled": True, "source": "docs", "target": "/opt/agent-docs/openpyxl"}}}
    path = tmp_path / "environment.yaml"; path.write_text(yaml.safe_dump(config))
    return path, source


def test_profile_reaches_both_harbor_agents_without_backend_kwargs(tmp_path):
    path, source = profile(tmp_path)
    config, _ = load_environment_config(path)
    assert describe(config)["setup"]["documentation"]["source"] == str(source)
    agents = [AgentConfig(import_path=f"agent_research.benchmarks.harbor_agent:Research{name}Agent")
              for name in ("MiniSwe", "Micro", "Swe")]
    job = job_config(config, job_name="j", jobs_dir=tmp_path, agents=agents, tasks=[TaskConfig(path=tmp_path)])
    assert job.environment.kwargs == {}
    assert all(a.kwargs["environment_setup"] == config["setup"] for a in job.agents)
    assert "environment_setup" not in agents[0].kwargs  # caller objects remain unchanged


def test_batch_snapshot_copies_documentation_not_a_live_source_reference(tmp_path):
    path, source = profile(tmp_path)
    config, _ = load_environment_config(path)
    output = tmp_path / "out"; (output / "config_snapshot").mkdir(parents=True)
    snapshot = save_environment_snapshot(config, output)
    (source / "index.md").write_text("changed after initialization")
    copied, _ = load_environment_config(snapshot)
    assert (Path(copied["setup"]["documentation"]["source"]) / "index.md").read_text() == "official documentation fixture"


class Environment:
    def __init__(self, fail=None): self.events = []; self.fail = fail
    async def exec(self, command, **kwargs):
        self.events.append(("exec", command))
        return SimpleNamespace(return_code=1 if self.fail and self.fail in command else 0)
    async def upload_dir(self, source_dir, target_dir):
        self.events.append(("upload", str(source_dir), target_dir))
        if self.fail == "upload": raise RuntimeError("upload failed")


def test_disabled_setup_never_touches_environment_or_prompt(tmp_path):
    env = Environment()
    setup = validate_setup({"documentation": {"enabled": False, "source": "missing"}}, tmp_path)
    assert asyncio.run(inject_documentation(env, setup, tmp_path)) == ("", {})
    assert env.events == [] and not (tmp_path / "documentation_setup.json").exists()


def test_upload_precedes_readability_check_and_records_actual_content(tmp_path):
    path, _ = profile(tmp_path)
    setup = load_environment_config(path)[0]["setup"]
    env = Environment()
    hint, metadata = asyncio.run(inject_documentation(env, setup, tmp_path))
    assert [event[0] for event in env.events] == ["exec", "upload", "exec"]
    assert "/opt/agent-docs/openpyxl/index.md" in Template(hint).render()
    assert len(metadata["files_sha256"]["index.md"]) == 64
    assert json.loads((tmp_path / "documentation_setup.json").read_text()) == metadata


@pytest.mark.parametrize("failure", ["mkdir", "upload", "test -r"])
def test_setup_failure_is_not_silently_treated_as_documentation_available(tmp_path, failure):
    path, _ = profile(tmp_path)
    with pytest.raises(RuntimeError):
        asyncio.run(inject_documentation(Environment(failure), load_environment_config(path)[0]["setup"], tmp_path))
    assert not (tmp_path / "documentation_setup.json").exists()


@pytest.mark.parametrize("doc", [
    {"enabled": "false"}, {"enabled": True}, {"enabled": True, "source": "missing"},
    {"enabled": False, "enabeld": True}, {"target": "/"}, {"target": "relative"},
    {"entrypoint": "../secret"}, {"entrypoint": "/secret"},
])
def test_bad_setup_fails_at_config_loading(tmp_path, doc):
    with pytest.raises(ValueError): validate_setup({"documentation": doc}, tmp_path)


def test_symlinks_not_copied_into_task_container(tmp_path):
    _, source = profile(tmp_path)
    (source / "outside").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlinks"):
        validate_setup({"documentation": {"enabled": True, "source": str(source)}}, tmp_path)


@pytest.mark.parametrize("harness", ["mini_swe", "micro", "swe_agent"])
def test_shared_setup_changes_system_template_before_agent_run(tmp_path, harness):
    from agent_research.benchmarks.harbor_agent import ResearchMiniSweAgent, ResearchMicroAgent, ResearchSweAgent
    from agent_research.agents.registry import load_adapter
    path, _ = profile(tmp_path)
    classes = {"mini_swe": ResearchMiniSweAgent, "micro": ResearchMicroAgent, "swe_agent": ResearchSweAgent}
    configs = {"mini_swe": "mini_swe_harbor", "micro": "micro", "swe_agent": "swe_agent_harbor"}
    # Avoid transport initialization: exercise the actual shared setup method and selected adapter config.
    agent = object.__new__(classes[harness])
    agent.adapter = load_adapter(Path(f"configs/agents/{configs[harness]}.yaml"))
    agent.logs_dir = tmp_path / "logs"
    agent.environment_setup = load_environment_config(path)[0]["setup"]
    before = agent.adapter.config["agent"]["system_template"]
    asyncio.run(agent.setup(Environment()))
    assert agent.adapter.config["agent"]["system_template"].startswith(before)
    assert "/opt/agent-docs/openpyxl/index.md" in agent.adapter.config["agent"]["system_template"]
