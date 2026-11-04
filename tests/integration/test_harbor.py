import asyncio
import json
import os
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
from agent_research.agents.mini_swe.adapter import ROOT, SMOKE_TASK
from agent_research.agents.mini_swe.environment import HarborEnvironmentBridge
from agent_research.benchmarks.harbor_agent import ResearchMiniSweAgent
from harbor.agents.factory import AgentFactory
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory
from minisweagent.exceptions import Submitted


class TemporaryTestEnvironment:
    """Test double only; real Docker coverage is opt-in below."""
    def __init__(self, workspace):
        self.workspace = workspace
        self.calls = []

    async def exec(self, command, cwd=None, timeout_sec=None):
        self.calls.append((command, cwd))
        if command == "test -d /workspace":
            return SimpleNamespace(stdout="", stderr="", return_code=0)
        process = await asyncio.create_subprocess_shell(command, cwd=self.workspace,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_sec)
        return SimpleNamespace(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)


def test_harbor_custom_agent_discovery(tmp_path):
    agent = AgentFactory.create_agent_from_import_path(
        "agent_research.benchmarks.harbor_agent:ResearchMiniSweAgent", logs_dir=tmp_path, smoke=True)
    assert isinstance(agent, ResearchMiniSweAgent)
    assert agent.version() == "2.4.6"


def test_bridge_routes_commands_and_writes_atif(tmp_path):
    async def run():
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        env = TemporaryTestEnvironment(workspace)
        logs = tmp_path / "logs"
        agent = ResearchMiniSweAgent(logs_dir=logs, smoke=True)
        context = AgentContext()
        await agent.setup(env)
        await agent.run(SMOKE_TASK, env, context)
        assert (workspace / "smoke.txt").read_bytes() == b"harbor-mini-ok\n"
        assert all(cwd == "/workspace" for _, cwd in env.calls[1:])
        assert context.metadata["exit_status"] == "Submitted"
        assert context.metadata["engineering_smoke"] is True
        native = json.loads((logs / "mini-swe-agent.trajectory.json").read_text())
        atif = Trajectory.model_validate_json((logs / "trajectory.json").read_text())
        assert native["info"]["mini_version"] == atif.agent.version == "2.4.6"
        assert len(atif.steps) > 0
    asyncio.run(run())


def test_failed_completion_marker_does_not_submit(tmp_path):
    async def run():
        env = TemporaryTestEnvironment(tmp_path)
        bridge = HarborEnvironmentBridge(env, asyncio.get_running_loop())
        result = await asyncio.to_thread(bridge.execute, {
            "command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'; exit 1"})
        assert result["returncode"] == 1
        with pytest.raises(Submitted):
            await asyncio.to_thread(bridge.execute, {
                "command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"})
    asyncio.run(run())


def test_cancelled_bridge_rejects_further_commands(tmp_path):
    async def run():
        env = TemporaryTestEnvironment(tmp_path)
        bridge = HarborEnvironmentBridge(env, asyncio.get_running_loop())
        bridge.cancel()
        with pytest.raises(RuntimeError, match="cancelled"):
            await asyncio.to_thread(bridge.execute, {"command": "touch should-not-exist"})
        assert not env.calls
    asyncio.run(run())


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="set RUN_DOCKER_TESTS=1")
def test_real_harbor_docker_verifier():
    output = ROOT / "results" / ("pytest-docker-" + uuid.uuid4().hex[:8])
    completed = subprocess.run([sys.executable, str(ROOT / "scripts/run_benchmark.py"),
                               "--smoke", "--output", str(output)], cwd=ROOT,
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    assert completed.returncode == 0, completed.stdout
    summary = json.loads((output / "summary.json").read_text())
    assert summary["passed"] is True
    assert summary["n_trials"] == 1
