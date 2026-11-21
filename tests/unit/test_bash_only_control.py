from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import litellm
from litellm import ModelResponse
import pytest
import yaml

from agent_research.agents.mini_swe.adapter import ROOT, MiniSweAdapter
from agent_research.common.config import extension_options
from agent_research.agents.mini_swe.extensions import ComposedModel
from agent_research.agents.mini_swe.environment import MiniExecutionEnvironment
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError


def selected_model():
    adapter = MiniSweAdapter(ROOT / "configs/agents/mini_swe.yaml",
        model_config_path=ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")
    return ComposedModel(context_options=extension_options(adapter.config, "context_management"),
        max_input_tokens=32000, max_output_tokens=4000, model_name="openai/test", cost_tracking="ignore_errors")


def test_native_bash_profile_shares_context_configuration_with_swe():
    mini = MiniSweAdapter(ROOT / "configs/agents/mini_swe.yaml")
    swe = MiniSweAdapter(ROOT / "configs/agents/spreadsheetbench_swe.yaml")
    for key in ("step_limit", "cost_limit", "wall_time_limit_seconds", "command_timeout_seconds"):
        assert mini.config["agent"][key] == swe.config["agent"][key]
    assert mini.config["extensions"] == swe.config["extensions"][:1]
    assert mini.config["harness"] == swe.config["harness"] == {"name": "mini_swe"}
    assert [item["name"] for item in swe.config["extensions"]] == ["context_management", "ssb-tools"]
    assert mini.config_sources["prompts"]["path"].endswith("/mini_swe_plain.yaml")
    assert mini.config["agent"]["instance_template"] == "{{ task }}"
    harbor = MiniSweAdapter(ROOT / "configs/agents/mini_swe_harbor.yaml")
    assert harbor.config["extensions"] == []


def test_api_and_token_counter_only_receive_bash_schema(monkeypatch):
    model = selected_model(); calls = []; contexts = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(litellm, "token_counter", lambda **kwargs: contexts.append(kwargs) or 1)
    model._request([{"role": "user", "content": "task"}])
    assert [t["function"]["name"] for t in calls[-1]["tools"]] == ["bash"]
    assert calls[-1]["max_tokens"] == 4000
    model.count_tokens([{"role": "user", "content": "task"}])
    assert "view_xlsx" not in str(contexts) and '"name": "submit"' not in str(contexts)
    model._request([{"role": "user", "content": "summarize"}], _summary=True)
    assert "tools" not in calls[-1] and "tool_choice" not in calls[-1]
    for name in ("view_xlsx", "submit"):
        response = ModelResponse(choices=[{"message": {"role": "assistant", "tool_calls": [{
            "id": "x", "type": "function", "function": {"name": name, "arguments": "{}"}}]}}])
        with pytest.raises(FormatError):
            model._parse_actions(response)


def test_bash_control_never_installs_helpers_and_can_submit(tmp_path):
    env = MiniExecutionEnvironment(LocalEnvironment(cwd=str(tmp_path)),
        timeout_template="{{ command }} timed out {{ timeout }}")
    assert env.execute({"command": "printf ordinary-bash"})["output"] == "ordinary-bash"
    assert "ssb-tools" not in env.serialize()["info"]
    from minisweagent.exceptions import Submitted
    with pytest.raises(Submitted):
        env.execute({"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"})


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="opt-in spreadsheet Docker")
def test_real_docker_bash_only_workbook_and_submission(tmp_path):
    # Replay the historical workbook smoke through a test-local legacy profile.
    data = yaml.safe_load((ROOT / "configs/agents/mini_swe.yaml").read_text())
    data["extensions"] = [{**data["extensions"][0], "name": "spreadsheetbench_swe", "tools": "bash_only"}]
    profile = tmp_path / "legacy-bash-only.yaml"
    profile.write_text(yaml.safe_dump(data))
    output = ROOT / "results" / ("pytest-bash-only-" + uuid.uuid4().hex[:8])
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_harbor_task.py"), "--smoke",
        "--task", str(ROOT / "datasets/mini-dataset/debugging-01-02"), "--output", str(output),
        "--agent-config", str(profile),
        "--model-config", str(ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")],
        capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    trial_path = next(output.glob("jobs/*/*/result.json"))
    trial = json.loads(trial_path.read_text())
    assert trial["exception_info"] is None
    trace = json.loads((trial_path.parent / "agent/mini-swe-agent.trajectory.json").read_text())
    assert trace["info"]["exit_status"] == "Submitted"
    assert "ssb-tools" not in trace["info"]
    assert {call["function"]["name"] for m in trace["messages"] for call in m.get("tool_calls", [])} == {"bash"}
    assert trace["info"]["context_management"]["configuration"]["name"] == "context_management"
    assert list((trial_path.parent / "artifacts/workbooks").glob("*.xlsx"))
    assert json.loads((output / "summary.json").read_text())["metrics"]["tool_calls_by_name"] == {"bash": 4}
