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
from agent_research.agents.mini_swe.extensions import SpreadsheetModel
from agent_research.agents.mini_swe.spreadsheet_tools import SpreadsheetEnvironment
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError


def selected_model():
    adapter = MiniSweAdapter(ROOT / "configs/agents/mini_swe.yaml",
        model_config_path=ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")
    return SpreadsheetModel(harness=extension_options(adapter.config, "spreadsheetbench_swe"), prompts=adapter.config["prompts"],
        max_input_tokens=32000, max_output_tokens=4000, model_name="openai/test", cost_tracking="ignore_errors")


def test_control_matches_swe_budgets_history_and_prompts():
    control = MiniSweAdapter(ROOT / "configs/agents/mini_swe.yaml")
    swe = MiniSweAdapter(ROOT / "configs/agents/spreadsheetbench_swe.yaml")
    assert control.config["agent"]["command_timeout_seconds"] == swe.config["agent"]["command_timeout_seconds"] == 120
    for key in ("step_limit", "cost_limit", "wall_time_limit_seconds", "system_template"):
        assert control.config["agent"][key] == swe.config["agent"][key]
    harness = extension_options(control.config, "spreadsheetbench_swe"); harness.pop("tools")
    assert harness == extension_options(swe.config, "spreadsheetbench_swe")
    assert control.config["harness"] == swe.config["harness"] == {"name": "mini_swe"}
    assert control.config_sources["prompts"]["path"].endswith("/mini_swe.yaml")
    prompts = control.config["prompts"]
    assert "## Tools" not in prompts["instance_template"]
    assert "view_xlsx" not in json.dumps(prompts) and "`submit`" not in json.dumps(prompts)
    for key in ("next_step_template", "next_step_no_output_template", "next_step_truncated_observation_template",
                "max_observation_length", "command_cancelled_timeout_template"):
        assert prompts[key] == swe.config["prompts"][key]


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
    env = SpreadsheetEnvironment(LocalEnvironment(cwd=str(tmp_path)), tools_enabled=False,
        timeout_template="{{ command }} timed out {{ timeout }}")
    assert env.execute({"command": "printf ordinary-bash"})["output"] == "ordinary-bash"
    assert not env.installed
    assert env.serialize()["info"]["baseline"]["tool_directory"] is None
    assert env.serialize()["info"]["baseline"]["viewer_sha256"] is None
    from minisweagent.exceptions import Submitted
    with pytest.raises(Submitted):
        env.execute({"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"})


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="opt-in spreadsheet Docker")
def test_real_docker_bash_only_workbook_and_submission():
    output = ROOT / "results" / ("pytest-bash-only-" + uuid.uuid4().hex[:8])
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_harbor_task.py"), "--smoke",
        "--task", str(ROOT / "datasets/mini-dataset/debugging-01-02"), "--output", str(output),
        "--agent-config", str(ROOT / "configs/agents/mini_swe.yaml"),
        "--model-config", str(ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml")],
        capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    trial_path = next(output.glob("jobs/*/*/result.json"))
    trial = json.loads(trial_path.read_text())
    assert trial["exception_info"] is None
    trace = json.loads((trial_path.parent / "agent/mini-swe-agent.trajectory.json").read_text())
    assert trace["info"]["exit_status"] == "Submitted"
    assert trace["info"]["baseline"]["tool_directory"] is None
    assert {call["function"]["name"] for m in trace["messages"] for call in m.get("tool_calls", [])} == {"bash"}
    assert trace["info"]["baseline"]["configuration"]["tools"] == "bash_only"
    assert list((trial_path.parent / "artifacts/workbooks").glob("*.xlsx"))
    assert json.loads((output / "summary.json").read_text())["metrics"]["tool_calls_by_name"] == {"bash": 4}
