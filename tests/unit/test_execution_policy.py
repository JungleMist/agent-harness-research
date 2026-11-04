import asyncio
from types import SimpleNamespace
import subprocess

import pytest

from agent_research.agents.mini_swe.adapter import MiniSweAdapter, SmokeModel
from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.agents.mini_swe.environment import HarborEnvironmentBridge, MiniExecutionEnvironment
from agent_research.common.execution import ExecutionEnvironment
from agent_research.common.task_metrics import native_metrics
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import TimeExceeded


@pytest.mark.parametrize("error", [RuntimeError("Command timed out after 1 seconds"),
    TimeoutError("watchdog"), subprocess.TimeoutExpired("slow", 1, output=b"partial")])
def test_timeout_feedback_three_consecutive_and_reset(error):
    class Env(LocalEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            if action["command"] == "completed":
                return {"output": "failed but finished", "returncode": 2}
            raise error
    env = ExecutionEnvironment(Env(timeout=1))
    for n in (1, 2):
        output = env.execute({"command": "slow", "tool_call_id": str(n)})
        assert output["extra"]["consecutive_timeouts"] == n and "timed out" in output["output"]
    env.execute({"command": "completed"})
    assert env.consecutive_timeouts == 0
    env.execute({"command": "slow"}); env.execute({"command": "slow"})
    # The neutral policy emits a stop decision; the mini layer translates it.
    with pytest.raises(StopDecision) as caught:
        env.execute({"command": "slow", "tool_call_id": "third"})
    assert caught.value.status is ExitStatus.TIME_EXCEEDED
    assert caught.value.messages[-2]["role"] == "tool"
    assert caught.value.messages[-2]["tool_call_id"] == "third"
    assert caught.value.messages[-1]["extra"]["exit_status"] == "TimeExceeded"
    assert env.serialize()["info"]["execution"]["tool_calls"] == 6
    mini = MiniExecutionEnvironment(Env(timeout=1))
    mini.execute({"command": "slow"}); mini.execute({"command": "slow"})
    with pytest.raises(TimeExceeded) as upstream:
        mini.execute({"command": "slow", "tool_call_id": "third"})
    assert upstream.value.messages[-1]["extra"]["exit_status"] == "TimeExceeded"


def test_non_timeout_runtime_errors_and_exit_124_are_not_reclassified():
    class Env(LocalEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            if action["command"] == "exit124":
                return {"output": "command's own code", "returncode": 124}
            raise RuntimeError("Docker daemon unavailable: connection timeout")
    env = ExecutionEnvironment(Env())
    assert env.execute({"command": "exit124"})["returncode"] == 124
    with pytest.raises(RuntimeError, match="Docker daemon"):
        env.execute({"command": "bad"})
    assert env.consecutive_timeouts == 0


def test_local_timeout_returns_feedback_to_next_model_query(tmp_path, monkeypatch):
    commands = ["sleep 3", "printf ok", "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"]
    class Model(SmokeModel):
        def __init__(self):
            super().__init__(commands)
        def query(self, messages, **kwargs):
            if self._sequence == 1:
                assert messages[-1]["role"] == "tool" and "timed out" in messages[-1]["content"]
            return super().query(messages, **kwargs)
    monkeypatch.setattr("agent_research.agents.mini_swe.adapter.SmokeModel", Model)
    result, data = MiniSweAdapter().run("offline", workdir=tmp_path, output=tmp_path/"trace.json",
        smoke=True, environment=LocalEnvironment(cwd=str(tmp_path), timeout=1))
    assert result["exit_status"] == "Submitted"
    metrics = native_metrics(data)
    assert metrics["rounds"] == metrics["model_calls"] == metrics["tool_calls"] == 3
    assert metrics["command_timeouts"] == 1


def test_harbor_runtime_timeout_feedback_reaches_model_and_third_timeout_exits(tmp_path, monkeypatch):
    class Model(SmokeModel):
        def __init__(self): super().__init__(["slow"] * 3)
        def query(self, messages, **kwargs):
            if self._sequence:
                assert messages[-1]["role"] == "tool" and "timed out" in messages[-1]["content"]
            return super().query(messages, **kwargs)
    class Harbor:
        async def exec(self, **kwargs):
            raise RuntimeError("Command timed out after 1 seconds")
    monkeypatch.setattr("agent_research.agents.mini_swe.adapter.SmokeModel", Model)
    async def exercise():
        bridge = HarborEnvironmentBridge(Harbor(), asyncio.get_running_loop(), timeout=1)
        try:
            return await asyncio.to_thread(MiniSweAdapter().run, "offline", workdir=tmp_path,
                output=tmp_path/"trace.json", smoke=True, environment=bridge)
        finally:
            bridge.cancel()
    result, data = asyncio.run(exercise())
    assert result["exit_status"] == "TimeExceeded"
    assert sum(m["role"] == "tool" for m in data["messages"]) == 3
    assert native_metrics(data)["command_timeouts"] == 3
    assert native_metrics(data)["tool_calls"] == 3


def test_local_cli_failure_still_has_summary(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    from agent_research.agents.mini_swe.adapter import ROOT
    spec = importlib.util.spec_from_file_location("local_failed_metrics", ROOT / "scripts/run_agent.py")
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    class Model(SmokeModel):
        def query(self, *args, **kwargs):
            raise RuntimeError("offline model failure")
    monkeypatch.setattr("agent_research.agents.mini_swe.adapter.SmokeModel", Model)
    monkeypatch.setattr(sys, "argv", ["run_agent.py", "--smoke", "--workdir", str(tmp_path),
                                     "--output", str(tmp_path / "trajectory.json")])
    with pytest.raises(RuntimeError, match="offline model failure"):
        cli.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["exit_status"] == "RuntimeError"
    assert summary["metrics"]["model_calls"] == 1
    assert summary["metrics"]["tool_calls"] == 0
    assert summary["metrics"]["input_tokens"] is None
