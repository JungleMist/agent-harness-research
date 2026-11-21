"""Same modules + scripted inputs give the same observable behavior on mini and micro."""
import json
import subprocess
from types import SimpleNamespace

import litellm
import pytest
import yaml

from agent_research.agents.registry import load_adapter
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK
from agent_research.common.task_metrics import chat_trajectory_metrics

TASK = "Repair the visible workbook.\n\nInput workbook: `/input.xlsx`.\nSave the completed workbook to `/output/result.xlsx`.\n"
COMPARED = ("rounds", "model_calls", "tool_calls", "command_timeouts", "input_tokens", "output_tokens", "tool_calls_by_name")


class ScriptedExecutor:
    """Neutral executor: scripted outputs, TimeoutError for commands containing 'slow'."""
    def __init__(self, output="ok\n"):
        self.config = SimpleNamespace(cwd="/workspace", timeout=1)
        self.output = output
        self.commands = []

    def execute(self, action, cwd="", *, timeout=None):
        command = action["command"]
        self.commands.append(command)
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command or command.endswith("; submit"):
            return {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 1 if "fail" in command else 0,
                    "exception_info": ""}
        if "slow" in command:
            raise subprocess.TimeoutExpired(command, 1, output=b"partial")
        if "fail" in command:
            return {"output": "failed but finished\n", "returncode": 2, "exception_info": ""}
        return {"output": "" if "import base64,json,pathlib;" in command else self.output, "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {"cwd": self.config.cwd, **kwargs}

    def serialize(self):
        return {"info": {}}

    def cancel(self):
        pass


def scripted(monkeypatch, commands):
    """Replace both harnesses' plain smoke scripts with the same commands."""
    import agent_research.agents.micro.smoke as micro_smoke
    import agent_research.agents.mini_swe.adapter as mini
    monkeypatch.setattr(mini, "SMOKE_COMMANDS", tuple(commands))
    monkeypatch.setattr(mini.SmokeModel.__init__, "__defaults__", (tuple(commands),))
    monkeypatch.setattr(micro_smoke, "SMOKE_COMMANDS", tuple(commands))


def run(harness_config, tmp_path, task=SMOKE_TASK, executor=None, step_limit=None, **kwargs):
    adapter = load_adapter(ROOT / harness_config, **kwargs)
    output = tmp_path / adapter.manifest.name / "trace.json"
    result, data = adapter.run(task, workdir=tmp_path, output=output, smoke=True,
                               executor=executor or ScriptedExecutor(), step_limit=step_limit)
    assert data == json.loads(output.read_text())
    return result, data


def chat(data):
    """Model-visible conversation, without bookkeeping that legitimately differs."""
    return [(m["role"], m.get("content"), m.get("tool_call_id"),
             [c["function"]["name"] + c["function"]["arguments"] for c in m.get("tool_calls") or []])
            for m in data["messages"] if m["role"] != "exit"] + [data["messages"][-1]["extra"]["exit_status"]]


def same(mini, micro):
    assert chat(mini) == chat(micro)
    left, right = chat_trajectory_metrics(mini), chat_trajectory_metrics(micro)
    assert {k: left[k] for k in COMPARED} == {k: right[k] for k in COMPARED}


@pytest.mark.parametrize(("commands", "status", "timeouts"), [
    (["printf ok", "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"], "Submitted", 0),
    (["slow", "slow", "fail", "slow", "slow", "slow"], "TimeExceeded", 5),
    (["printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'; fail"], "LimitsExceeded", 0),
], ids=["submit", "timeouts", "failed_marker"])
def test_plain_loop_timeout_policy_and_submission(tmp_path, monkeypatch, commands, status, timeouts):
    # A failed completion command (nonzero exit) must not submit; the step limit then ends the run.
    commands = commands + ["printf more"] * 3
    scripted(monkeypatch, commands)
    results = [run(config, tmp_path, step_limit=len(commands)) for config in ("configs/agents/mini_swe_harbor.yaml", "configs/agents/micro.yaml")]
    (mini_result, mini), (micro_result, micro) = results
    same(mini, micro)
    assert mini_result["exit_status"] == micro_result["exit_status"] == status
    assert chat_trajectory_metrics(micro)["command_timeouts"] == timeouts


def test_step_limit_counts_and_is_not_success(tmp_path):
    adapters = [load_adapter(ROOT / c) for c in ("configs/agents/mini_swe_harbor.yaml", "configs/agents/micro.yaml")]
    runs = [a.run(SMOKE_TASK, workdir=tmp_path, output=tmp_path / f"{a.manifest.name}.json", smoke=True,
                  executor=ScriptedExecutor(), step_limit=1) for a in adapters]
    assert [r["exit_status"] for r, _ in runs] == ["LimitsExceeded"] * 2
    assert [d["info"]["model_stats"]["api_calls"] for _, d in runs] == [1, 1]
    same(runs[0][1], runs[1][1])


def micro_fixture(agent_config, tmp_path):
    """Exercise compatibility with existing snapshots using a test-local profile."""
    data = yaml.safe_load(agent_config.read_text())
    data["harness"] = {"name": "micro"}
    if "prompt_config" in data:
        data["prompt_config"] = str((agent_config.parent / data["prompt_config"]).resolve())
    path = tmp_path / "micro_fixture.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(("variant", "output"), [("bash_only", "x" * 3000), ("spreadsheet", "Sheets: ['A B']\n" + "x" * 3000)],
                         ids=["bash_only", "spreadsheet"])
def test_spreadsheet_context_compaction_and_shared_budget(tmp_path, monkeypatch, variant, output):
    monkeypatch.setattr(litellm, "token_counter", lambda model=None, messages=None, text=None, **_:
                        len(text or "") if messages is None else sum(len(str(m.get("content", ""))) for m in messages))
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump({"model": {"name": "openai/test", "max_input_tokens": 6000, "max_output_tokens": 4000}}))
    agent = ROOT / "configs/agents" / ("mini_swe.yaml" if variant == "bash_only" else "spreadsheetbench_swe.yaml")
    traces = [run(config, tmp_path, TASK, ScriptedExecutor(output), model_config=model)
              for config in (agent, micro_fixture(agent, tmp_path))]
    (_, mini), (_, micro) = traces
    same(mini, micro)
    for key in ("context_requests", "summary_usage", "context_compaction", "configuration"):
        assert mini["info"]["context_management"][key] == micro["info"]["context_management"][key], key
    baseline = micro["info"]["context_management"]
    assert baseline["context_compaction"] and (variant == "bash_only" or baseline["summary_usage"])
    actions = [m for m in micro["messages"] if m.get("role") == "assistant"]
    # Summary requests share the call budget and are counted as model calls.
    assert micro["info"]["model_stats"]["api_calls"] == len(actions) + len(baseline["summary_usage"])
    assert mini["info"]["exit_status"] == micro["info"]["exit_status"] == "Submitted"


def test_summary_budget_exhaustion_exits_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(litellm, "token_counter", lambda model=None, messages=None, text=None, **_:
                        len(text or "") if messages is None else sum(len(str(m.get("content", ""))) for m in messages))
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump({"model": {"name": "openai/test", "max_input_tokens": 6000, "max_output_tokens": 4000}}))
    traces = []
    agent = ROOT / "configs/agents/spreadsheetbench_swe.yaml"
    for config in (agent, micro_fixture(agent, tmp_path)):
        adapter = load_adapter(config, model_config=model)
        traces.append(adapter.run(TASK, workdir=tmp_path, output=tmp_path / f"{adapter.manifest.name}.json", smoke=True,
                                  executor=ScriptedExecutor("x" * 3000), step_limit=5)[1])
    same(*traces)
    assert [t["messages"][-1]["extra"].get("baseline_exit_reason") for t in traces] == ["exit_cost_or_calls"] * 2
