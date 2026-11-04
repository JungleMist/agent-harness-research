"""Real Harbor Docker timeout feedback, without calling any model API."""
import asyncio
import importlib.util
import json
import os
import uuid

import pytest
import yaml

from agent_research.agents.mini_swe.adapter import ROOT, SmokeModel


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="opt-in real Docker timeout")
@pytest.mark.parametrize("recover", [True, False])
def test_real_docker_command_timeout_feedback_and_metrics(tmp_path, monkeypatch, recover):
    def load(name):
        spec = importlib.util.spec_from_file_location("timeout_" + name, ROOT / f"scripts/{name}.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module
    smoke = load("run_benchmark")
    runner = load("run_harbor_task")
    image = yaml.safe_load((ROOT / "configs/experiments/baseline.yaml").read_text())["docker_image"]
    task = tmp_path / "dataset/timeout-case"
    smoke.create_smoke_task(task, image)
    commands = ["sleep 3"] * 3 if not recover else ["sleep 3",
        "printf 'harbor-mini-ok\\n' > smoke.txt; printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"]
    class Model(SmokeModel):
        def __init__(self): super().__init__(commands)
        def query(self, messages, **kwargs):
            if self._sequence:
                assert messages[-1]["role"] == "tool" and "timed out" in messages[-1]["content"]
            return super().query(messages, **kwargs)
    monkeypatch.setattr("agent_research.agents.mini_swe.adapter.SmokeModel", Model)
    output = ROOT / "results" / ("pytest-command-timeout-" + uuid.uuid4().hex[:8])
    result = asyncio.run(runner.run(task, output, None, 10, 60, 1, True))
    assert len(result) == 1 and result[0]["exception"] is None
    assert result[0]["rewards"] == {"reward": 1.0 if recover else 0.0}
    native_path = next(output.glob("jobs/*/*/agent/mini-swe-agent.trajectory.json"))
    native = json.loads(native_path.read_text())
    assert native["info"]["exit_status"] == ("Submitted" if recover else "TimeExceeded")
    metrics = json.loads((output / "summary.json").read_text())["metrics"]
    assert metrics["rounds"] == metrics["model_calls"] == metrics["tool_calls"] == (2 if recover else 3)
    assert metrics["command_timeouts"] == (1 if recover else 3)
    assert metrics["input_tokens"] == metrics["output_tokens"] == 0
    assert metrics["agent_elapsed_seconds"] > 0 and metrics["elapsed_seconds"] > 0
