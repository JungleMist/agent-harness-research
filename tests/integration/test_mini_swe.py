import json
from importlib.metadata import version

import pytest
from agent_research.agents.mini_swe.adapter import SMOKE_TASK, MiniSweAdapter, SmokeModel
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment


def test_pinned_versions():
    assert version("mini-swe-agent") == "2.4.6"
    assert version("harbor") == "0.25.0"


def test_real_mini_loop_saves_native_trajectory(tmp_path):
    output = tmp_path / "native.json"
    result, data = MiniSweAdapter().run(SMOKE_TASK, workdir=tmp_path, output=output, smoke=True)
    assert result["exit_status"] == "Submitted"
    assert (tmp_path / "smoke.txt").read_bytes() == b"harbor-mini-ok\n"
    assert data == json.loads(output.read_text())
    assert data["info"]["mini_version"] == "2.4.6"
    assert data["info"]["model_stats"]["api_calls"] == 3
    assert data["info"]["engineering_smoke"] is True
    assert any(m["role"] == "tool" and "harbor-mini-ok" in m["content"] for m in data["messages"])


def test_step_limit_is_not_a_success(tmp_path):
    result, data = MiniSweAdapter().run(SMOKE_TASK, workdir=tmp_path, output=tmp_path / "limit.json",
                                      smoke=True, step_limit=1)
    assert result["exit_status"] == "LimitsExceeded"
    assert data["info"]["model_stats"]["api_calls"] == 1
    assert data["info"]["exit_status"] != "Submitted"


def test_unexpected_model_error_still_saves_trajectory(tmp_path):
    class BrokenModel(SmokeModel):
        def query(self, messages, **kwargs):
            raise RuntimeError("deliberate model failure")

    path = tmp_path / "failure.json"
    agent = DefaultAgent(BrokenModel(), LocalEnvironment(cwd=str(tmp_path)),
                         system_template="test", instance_template="{{ task }}", output_path=path)
    with pytest.raises(RuntimeError, match="deliberate model failure"):
        agent.run("test")
    assert json.loads(path.read_text())["info"]["exit_status"] == "RuntimeError"
