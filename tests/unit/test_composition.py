"""Registry, config-time capability checks, legacy reading and dependency direction."""
import asyncio
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import yaml

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.agents.registry import harness_manifest, load_adapter
from agent_research.common.composition import check_composition
from agent_research.common.config import compose_config
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK
from agent_research.common.task_metrics import collect_task_metrics
from agent_research.optimizations import context_management
from agent_research.optimizations.base import ModuleManifest

SRC = ROOT / "src/agent_research"


def agent_yaml(tmp_path, **sections):
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"agent": {"step_limit": 3}, "environment": {"timeout": 5}, **sections}))
    return path


def test_mini_and_swe_agent_reject_a_module_they_cannot_host(tmp_path, monkeypatch):
    needs_loop = ModuleManifest(name="context_management", requires=frozenset({"loop.control", "context.prepare"}), layer="semantic")
    monkeypatch.setattr(context_management, "MANIFEST", needs_loop)
    for harness in ("mini_swe", "swe_agent", "codebuddy"):
        path = agent_yaml(tmp_path, harness={"name": harness}, extensions=[{"name": "context_management"}])
        with pytest.raises(ValueError, match=rf"Harness '{harness}' cannot run this composition: extension 'context_management' requires loop.control"):
            compose_config(path)
    micro = agent_yaml(tmp_path, harness={"name": "micro"}, extensions=[{"name": "context_management"}])
    assert compose_config(micro)[0]["harness"] == {"name": "micro"}


@pytest.mark.parametrize(("sections", "match"), [
    ({"harness": {"name": "openhands"}}, "Unknown harness 'openhands'"),
    ({"extensions": [{"name": "nope"}]}, "Unknown extension 'nope'"),
    ({"extensions": [{"name": "context_management"}, {"name": "context_management"}]}, "only once"),
])
def test_unknown_or_repeated_selection_is_a_config_error(tmp_path, sections, match):
    with pytest.raises(ValueError, match=match):
        compose_config(agent_yaml(tmp_path, **sections))


def test_legacy_profiles_and_snapshots_read_as_mini_plus_extension(tmp_path):
    legacy = agent_yaml(tmp_path, harness={"name": "spreadsheetbench_swe", "tools": "bash_only"})
    config, sources = compose_config(legacy)
    assert config["harness"] == {"name": "mini_swe"}
    assert config["extensions"] == [{"name": "context_management"}]
    assert sources["prompts"]["path"].endswith("/mini_swe.yaml")
    plain, _ = compose_config(agent_yaml(tmp_path))
    assert (plain["harness"], plain["extensions"]) == ({"name": "mini_swe"}, [])
    # A normalized effective snapshot loads back to the same composition.
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(yaml.safe_dump(config))
    assert compose_config(snapshot)[0]["extensions"] == config["extensions"]
    full = agent_yaml(tmp_path, harness={"name": "mini_swe"}, extensions=[{"name": "spreadsheetbench_swe"}])
    config, sources = compose_config(full)
    assert config["extensions"] == [{"name": "context_management"}, {"name": "ssb-tools"}]
    assert sources["prompts"]["path"].endswith("/spreadsheetbench_swe.yaml")



def test_report_lists_harness_capabilities_and_extension_requirements():
    micro = check_composition(compose_config(ROOT / "configs/agents/micro.yaml")[0])
    mini = check_composition(compose_config(ROOT / "configs/agents/mini_swe.yaml")[0])
    swe = check_composition(compose_config(ROOT / "configs/agents/swe_agent.yaml")[0])
    swe_ssb = check_composition(compose_config(ROOT / "configs/agents/swe_agent_ssb_compact.yaml")[0])
    codebuddy = check_composition(compose_config(ROOT / "configs/agents/codebuddy.yaml")[0])
    assert micro["harness"] == "micro" and "loop.control" in micro["provides"]
    assert micro["extensions"] == []
    assert mini["extensions"][0]["name"] == "context_management"
    assert "loop.control" not in harness_manifest("mini_swe").provides
    assert swe["harness"] == "swe_agent" and "loop.control" not in swe["provides"]
    assert swe["extensions"][0]["name"] == "context_management"
    assert [ext["name"] for ext in swe_ssb["extensions"]] == ["context_management", "ssb-tools"]
    assert "loop.control" not in harness_manifest("swe_agent").provides
    assert {"context.prepare", "execution.middleware", "termination.stop"} <= harness_manifest("swe_agent").provides
    assert codebuddy["harness"] == "codebuddy" and "loop.control" not in codebuddy["provides"]
    assert codebuddy["extensions"][0]["name"] == "context_management"
    assert harness_manifest("codebuddy").limits


def test_stop_decision_is_gradable_only():
    assert ExitStatus.parse("RepeatedFormatError") is ExitStatus.OTHER
    assert ExitStatus.parse("Other") is ExitStatus.OTHER
    with pytest.raises(ValueError):
        StopDecision(ExitStatus.OTHER)


def test_harness_written_metrics_file_is_the_first_source(tmp_path):
    trial = tmp_path / "jobs/job/task__a/agent"
    trial.mkdir(parents=True)
    (trial / "metrics.json").write_text(json.dumps({"input_tokens": 5, "output_tokens": 2, "rounds": 1, "model_calls": 2,
        "tool_calls": 1, "tool_calls_by_name": {"bash": 1}, "token_usage_complete": True}))
    (trial / "micro.trajectory.json").write_text(json.dumps({"messages": [], "info": {}}))
    (trial / "trajectory.json").write_text(json.dumps({"steps": [], "final_metrics": {"total_prompt_tokens": 99}}))
    metrics = collect_task_metrics(tmp_path)
    assert (metrics["input_tokens"], metrics["total_tokens"], metrics["model_calls"]) == (5, 7, 2)
    assert metrics["attempts"][0]["metrics"]["source"] == "metrics"
    (trial / "metrics.json").unlink()
    # Without it, any harness's native chat trajectory is read before ATIF.
    assert collect_task_metrics(tmp_path)["attempts"][0]["metrics"]["source"] == "native"


def test_micro_runs_through_the_shared_harbor_agent(tmp_path):
    from agent_research.benchmarks.harbor_agent import ResearchMicroAgent
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Trajectory

    class Environment:
        async def exec(self, command, cwd=None, timeout_sec=None):
            if command == "test -d /workspace":
                return SimpleNamespace(stdout="", stderr="", return_code=0)
            process = await asyncio.create_subprocess_shell(command, cwd=tmp_path,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await process.communicate()
            return SimpleNamespace(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)

    async def run():
        agent = ResearchMicroAgent(logs_dir=tmp_path / "logs", smoke=True)
        context = AgentContext()
        await agent.setup(Environment())
        await agent.run(SMOKE_TASK, Environment(), context)
        return context
    context = asyncio.run(run())
    assert (tmp_path / "smoke.txt").read_text() == "harbor-mini-ok\n"
    assert context.metadata["exit_status"] == "Submitted" and context.metadata["composition"]["harness"] == "micro"
    atif = Trajectory.model_validate_json((tmp_path / "logs/trajectory.json").read_text())
    assert atif.agent.name == "micro" and len(atif.steps) > 0
    assert json.loads((tmp_path / "logs/metrics.json").read_text())["tool_calls_by_name"] == {"bash": 3}
    with pytest.raises(ValueError, match="selects harness 'mini_swe'"):
        ResearchMicroAgent(logs_dir=tmp_path / "other", smoke=True,
                           config_path=str(ROOT / "configs/agents/mini_swe_harbor.yaml"))


def test_swe_agent_runs_through_the_shared_harbor_agent(tmp_path):
    from agent_research.benchmarks.harbor_agent import ResearchSweAgent
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Trajectory

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class Environment:
        async def exec(self, command, cwd=None, timeout_sec=None):
            if command == "test -d /workspace":
                return SimpleNamespace(stdout="", stderr="", return_code=0)
            process = await asyncio.create_subprocess_shell(command, cwd=workspace,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await process.communicate()
            return SimpleNamespace(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)

    async def run():
        agent = ResearchSweAgent(logs_dir=tmp_path / "logs", smoke=True,
                                 config_path=str(ROOT / "configs/agents/swe_agent_harbor.yaml"))
        context = AgentContext()
        await agent.setup(Environment())
        await agent.run(SMOKE_TASK, Environment(), context)
        return context

    context = asyncio.run(run())
    assert (workspace / "smoke.txt").read_text() == "harbor-mini-ok\n"
    assert context.metadata["exit_status"] == "Submitted"
    assert context.metadata["composition"]["harness"] == "swe_agent"
    raw_traj = json.loads((tmp_path / "logs/swe-agent.traj").read_text())
    assert isinstance(raw_traj["trajectory"], list) and isinstance(raw_traj["history"], list)
    native_chat = json.loads((tmp_path / "logs/swe-agent.trajectory.json").read_text())
    assert native_chat["trajectory_format"] == "swe-agent-chat-1"
    assert native_chat["info"]["raw_traj_path"].endswith("swe-agent.traj")
    atif = Trajectory.model_validate_json((tmp_path / "logs/trajectory.json").read_text())
    assert atif.agent.name == "swe-agent" and len(atif.steps) > 0
    assert atif.extra["observation_metadata"]["status"] == "enriched"
    assert json.loads((tmp_path / "logs/metrics.json").read_text())["tool_calls_by_name"] == {"bash": 3}
    with pytest.raises(ValueError, match="selects harness 'mini_swe'"):
        ResearchSweAgent(logs_dir=tmp_path / "other", smoke=True,
                           config_path=str(ROOT / "configs/agents/mini_swe_harbor.yaml"))


def test_registry_dispatch_selects_the_configured_harness():
    from agent_research.agents.registry import harbor_agent_import_path
    assert type(load_adapter(ROOT / "configs/agents/micro.yaml")).__name__ == "MicroAdapter"
    assert type(load_adapter(ROOT / "configs/agents/mini_swe.yaml")).__name__ == "MiniSweAdapter"
    assert type(load_adapter(ROOT / "configs/agents/swe_agent.yaml")).__name__ == "SweAgentAdapter"
    assert type(load_adapter(ROOT / "configs/agents/swe_agent_harbor.yaml")).__name__ == "SweAgentAdapter"
    assert type(load_adapter(ROOT / "configs/agents/codebuddy.yaml")).__name__ == "CodeBuddyAdapter"
    assert harbor_agent_import_path("swe_agent") == "agent_research.benchmarks.harbor_agent:ResearchSweAgent"
    assert harbor_agent_import_path("codebuddy") == "agent_research.benchmarks.harbor_agent:ResearchCodeBuddyAgent"


def imports(path: Path) -> str:
    return "\n".join(line for line in path.read_text().splitlines() if re.match(r"\s*(from|import) ", line))


def test_dependency_direction():
    neutral = [SRC / "agents/base.py", SRC / "agents/registry.py", *(SRC / "common").rglob("*.py"),
               *(SRC / "optimizations").rglob("*.py"), *(SRC / "tools").rglob("*.py"), *(SRC / "benchmarks").rglob("*.py")]
    for path in neutral:
        text = imports(path)
        for forbidden in ("minisweagent", "sweagent", "swerex", "agents.mini_swe", "agents.micro", "agents.swe_agent", "agents.codebuddy"):
            assert not re.search(rf"\b{re.escape(forbidden)}\b", text), (path, forbidden)
    assert "agent_research" not in imports(SRC / "agents/base.py").replace("from __future__", "")
    harnesses = {"mini_swe": ("minisweagent",), "micro": (), "swe_agent": ("sweagent", "swerex"), "codebuddy": ()}
    for own in harnesses:
        others = [name for name in harnesses if name != own]
        forbidden_pkgs = [pkg for name, pkgs in harnesses.items() if name != own for pkg in pkgs]
        for path in (SRC / "agents" / own).rglob("*.py"):
            imp_text = imports(path)
            raw_text = path.read_text()
            for other in others:
                assert not re.search(rf"\bagents\.{re.escape(other)}\b", raw_text), (path, other)
            for pkg in forbidden_pkgs:
                assert not re.search(rf"\b{re.escape(pkg)}\b", imp_text), (path, pkg)
