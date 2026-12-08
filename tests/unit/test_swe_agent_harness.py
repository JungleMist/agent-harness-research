"""Unit tests for the SWE-agent harness: persistent bash, /root redirection, timeouts, submission, RSI/GEPA, secret scrubbing."""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import litellm
import pytest
import yaml

from agent_research.agents.swe_agent.adapter import SweAgentAdapter
from agent_research.agents.swe_agent.model import ResearchSweModel, SmokeSweModel
from agent_research.agents.swe_agent.runtime import ExecutorDeployment, PersistentBashRuntime
from agent_research.common.config import compose_config
from agent_research.common.executors import LocalExecutor
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK, scripted_response
from agent_research.common.task_metrics import chat_trajectory_metrics
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import apply_candidate
from agent_research.optimizations.self_improvement.apply import apply_state
from rsi import AgentState
from sweagent.tools.tools import ToolConfig
from swerex.runtime.abstract import (
    BashAction,
    Command,
    CreateBashSessionRequest,
    ReadFileRequest,
    UploadRequest,
    WriteFileRequest,
)


def _install_openpyxl_stub(pylib: Path) -> Path:
    """Provide a minimal openpyxl stub for host tests where openpyxl is not installed in .venv."""
    pkg = pylib / "openpyxl"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        '''
class _Cell:
    def __init__(self, row, column, value):
        self.row = row
        self.column = column
        self.value = value

class _Sheet:
    def __init__(self, title="DataSheet"):
        self.title = title
        self.sheet_state = "visible"
        self.max_row = 1
        self.max_column = 1
        self._cells = {(1, 1): _Cell(1, 1, "hello")}
    def iter_rows(self):
        return [[self._cells[(1, 1)]]]
    def cell(self, row, column):
        return self._cells.get((row, column), _Cell(row, column, None))

class _Workbook:
    def __init__(self):
        self.sheetnames = ["DataSheet"]
        self._sheets = {"DataSheet": _Sheet("DataSheet")}
    def __getitem__(self, name):
        return self._sheets[name]
    def close(self):
        pass

def load_workbook(path, data_only=False):
    return _Workbook()
'''
    )
    (pkg / "utils.py").write_text(
        '''
def get_column_letter(col_idx):
    return chr(ord("A") + col_idx - 1)
'''
    )
    return pylib


def _patch_smoke_calls(monkeypatch, calls):
    """Force SmokeSweModel to emit an explicit sequence of (tool_name, args_dict) calls."""
    call_tuple = tuple(calls)

    def _init(self, *, tools=None, commands=None, task_context=None, ssb_tools=False, model_name="engineering_smoke", **kwargs):
        kwargs.pop("cost_tracking", None)
        kwargs.pop("api_key", None)
        ResearchSweModel.__init__(
            self,
            model_name=model_name,
            tools=tools or ToolConfig(),
            cost_tracking="ignore_errors",
            api_key=None,
            **kwargs,
        )
        self.ssb_tools = ssb_tools
        self.task_context = dict(task_context or {})
        self._calls = iter(call_tuple)
        self._prefix = "test-smoke-"
        self._thought = "Test scripted step."
        self._sequence = 0

    monkeypatch.setattr(SmokeSweModel, "__init__", _init)


def test_persistent_bash_session_preserves_state_and_native_tools(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sample_xlsx = ROOT / "datasets/mini-dataset/debugging-01-02/environment/input.xlsx"
    shutil.copy2(sample_xlsx, workspace / "input.xlsx")
    pylib = _install_openpyxl_stub(tmp_path / "pylib")

    _patch_smoke_calls(
        monkeypatch,
        [
            ("bash", {"command": f"mkdir -p sub && cd sub && export PERSIST_ENV=from_step1 PYTHONPATH={pylib} && shell_var=42"}),
            ("bash", {"command": 'pwd && printf "VAR=%s:%s\\n" "$PERSIST_ENV" "$shell_var"'}),
            ("bash", {"command": "which view_xlsx && which submit && cat /root/state.json"}),
            ("view_xlsx", {"file_path": str(workspace / "input.xlsx"), "mode": "list"}),
            ("view_xlsx", {"file_path": str(workspace / "input.xlsx"), "mode": "content", "sheet": "DataSheet", "start_row": 1, "end_row": 5}),
            ("bash", {"command": f"mkdir -p {workspace / 'out'} && cp {workspace / 'input.xlsx'} {workspace / 'out/result.xlsx'}"}),
            ("submit", {}),
        ],
    )

    task = (
        "Inspect and copy the workbook.\n\n"
        f"Input workbook: `{workspace / 'input.xlsx'}`.\n"
        f"Save the completed workbook to `{workspace / 'out/result.xlsx'}`.\n"
    )
    output = tmp_path / "swe-agent.trajectory.json"
    result, chat_data = SweAgentAdapter(ROOT / "configs/agents/swe_agent_ssb.yaml").run(
        task, workdir=workspace, output=output, smoke=True
    )

    assert result["exit_status"] == "Submitted"
    assert (workspace / "out/result.xlsx").is_file()
    tool_msgs = [m for m in chat_data["messages"] if m["role"] == "tool"]
    assert "sub" in tool_msgs[1]["content"]
    assert "VAR=from_step1:42" in tool_msgs[1]["content"]
    assert "view_xlsx" in tool_msgs[2]["content"] and "submit" in tool_msgs[2]["content"]
    assert "{}" in tool_msgs[2]["content"]
    assert "Sheets: ['DataSheet']" in tool_msgs[3]["content"]
    assert "hello" in tool_msgs[4]["content"]
    assert "ssb-tools" in chat_data["info"]
    assert (tmp_path / "swe-agent.traj").is_file()


def test_non_root_virtual_root_redirection_local_and_remote(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # 1. LocalExecutor non-root redirection (force un-writable /root probe so test works even if run as root).
    monkeypatch.setattr(PersistentBashRuntime, "_probe_local_root", lambda self: str(Path(self.session_dir) / "root"))
    deployment = ExecutorDeployment(LocalExecutor(cwd=workspace, timeout=10))

    async def exercise_local():
        await deployment.start()
        rt = deployment.runtime
        try:
            assert rt.virtual_root == str(Path(rt.session_dir) / "root")
            await rt.create_session(CreateBashSessionRequest(session="default"))
            bundle_dir = (ROOT / "third_party/swe-agent/tools/view_xlsx").resolve()
            await rt.upload(UploadRequest(source_path=str(bundle_dir), target_path="/root/tools/view_xlsx"))
            await rt.write_file(WriteFileRequest(path="/root/state.json", content='{"ok": true}'))
            read_res = await rt.read_file(ReadFileRequest(path="/root/state.json"))
            assert json.loads(read_res.content) == {"ok": True}
            exec_res = await rt.execute(Command(command="test -f /root/tools/view_xlsx/bin/view_xlsx && echo FOUND", shell=True))
            assert exec_res.exit_code == 0 and "FOUND" in exec_res.stdout
            obs = await rt.run_in_session(BashAction(command='echo "ROOT=$ROOT" && cat /root/state.json', session="default"))
            assert f"ROOT={rt.virtual_root}" in obs.output
            assert '{"ok": true}' in obs.output
        finally:
            await deployment.stop()

    asyncio.run(exercise_local())

    # 2. Remote (non-LocalExecutor) non-root redirection via Harbor-style Executor.
    class FakeRemoteExecutor:
        def __init__(self):
            self.config = SimpleNamespace(cwd="/workspace", timeout=10)
            self.calls = []

        def execute(self, action, cwd="", *, timeout=None):
            cmd = action["command"]
            self.calls.append(cmd)
            if "WRITABLE" in cmd and "VIRTUAL" in cmd:
                return {"output": "VIRTUAL\n", "returncode": 0, "exception_info": ""}
            if "read_text" in cmd:
                import base64
                return {"output": base64.b64encode(b'{"remote": 1}').decode("ascii"), "returncode": 0, "exception_info": ""}
            return {"output": "", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return {"cwd": "/workspace"}

        def serialize(self):
            return {"info": {}}

    remote_rt = PersistentBashRuntime(FakeRemoteExecutor(), workdir="/workspace")
    remote_rt._ensure_initialized()
    assert remote_rt.virtual_root == f"{remote_rt.session_dir}/root"
    assert asyncio.run(remote_rt.read_file(ReadFileRequest(path="/root/state.json"))).content == '{"remote": 1}'
    assert any(f"{remote_rt.session_dir}/root/state.json" in c for c in remote_rt._executor.calls)
    asyncio.run(remote_rt.close())


def test_three_consecutive_timeouts_yield_time_exceeded_with_preserved_third_observation(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _patch_smoke_calls(
        monkeypatch,
        [
            ("bash", {"command": "sleep 3; echo one"}),
            ("bash", {"command": "sleep 3; echo two"}),
            ("bash", {"command": "echo reset_ok && false"}),  # nonzero exit still resets consecutive timeouts
            ("bash", {"command": "sleep 3; echo t1"}),
            ("bash", {"command": "sleep 3; echo t2"}),
            ("bash", {"command": "sleep 3; echo t3"}),
        ],
    )
    adapter = SweAgentAdapter(ROOT / "configs/agents/swe_agent_harbor.yaml")
    adapter.config["agent"]["command_timeout_seconds"] = 1
    output = tmp_path / "swe-agent.trajectory.json"
    result, chat_data = adapter.run(
        SMOKE_TASK,
        workdir=workspace,
        output=output,
        smoke=True,
        executor=LocalExecutor(cwd=workspace, timeout=1),
        step_limit=10,
    )

    assert result["exit_status"] == "TimeExceeded"
    metrics = chat_trajectory_metrics(chat_data)
    assert metrics["tool_calls"] == 6
    assert metrics["command_timeouts"] == 5
    tool_msgs = [m for m in chat_data["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 6
    assert "timed out" in tool_msgs[-1]["content"]
    assert tool_msgs[-1]["extra"]["timed_out"] is True
    assert tool_msgs[-1]["extra"]["consecutive_timeouts"] == 3
    assert chat_data["messages"][-1]["role"] == "exit"
    assert chat_data["messages"][-1]["extra"]["exit_status"] == "TimeExceeded"
    raw_traj = json.loads((tmp_path / "swe-agent.traj").read_text())
    assert raw_traj["info"]["exit_status"] == "TimeExceeded"
    assert len(raw_traj["trajectory"]) == 6


def test_nonzero_exit_completion_marker_does_not_submit(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _patch_smoke_calls(
        monkeypatch,
        [
            ("bash", {"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'; exit 1"}),
            ("bash", {"command": "printf 'still running\\n'"}),
        ],
    )
    output = tmp_path / "swe-agent.trajectory.json"
    result, chat_data = SweAgentAdapter(ROOT / "configs/agents/swe_agent_harbor.yaml").run(
        SMOKE_TASK, workdir=workspace, output=output, smoke=True, step_limit=2
    )
    assert result["exit_status"] == "LimitsExceeded"
    assert chat_data["messages"][-1]["extra"]["exit_status"] == "LimitsExceeded"
    tool_msgs = [m for m in chat_data["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0]["extra"]["returncode"] == 1


def test_rsi_apply_state_and_gepa_apply_candidate_compatibility(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copy2(ROOT / "datasets/mini-dataset/debugging-01-02/environment/input.xlsx", workspace / "input.xlsx")
    pylib = _install_openpyxl_stub(tmp_path / "pylib")
    monkeypatch.setenv("PYTHONPATH", str(pylib))

    task_dir = tmp_path / "debugging-01-01"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[metadata]\ncategory = "Debugging"\n')
    task_text = (
        "Fix workbook.\n\n"
        f"Input workbook: `{workspace / 'input.xlsx'}`.\n"
        f"Save the completed workbook to `{workspace / 'out/result.xlsx'}`.\n"
    )

    # 1. RSI apply_state compatibility on swe_agent_ssb_compact.yaml
    state = AgentState.from_dict({
        "schema_version": 2,
        "max_lessons": 4,
        "metadata": {"engineering_smoke": True, "round": 1},
        "evidence_categories": {"r1:t:1": "Debugging"},
        "lessons": [{
            "condition": "editing formulas",
            "action": "verify {sheet} cell coordinates before submit",
            "category": "Debugging",
            "evidence_ids": ["r1:t:1"],
        }],
        "blocks": {"inspection_guidance": {"text": "Check {{spreadsheet_path}} sheet names first.", "evidence_ids": ["r1:t:1"]}},
    })
    state_path = state.save(tmp_path / "state.json")
    rsi_config, _ = compose_config(ROOT / "configs/agents/swe_agent_ssb_compact.yaml")
    rsi_meta = apply_state(rsi_config, task_dir, state_path, smoke=True)
    assert rsi_meta["rsi_state"]["lesson_ids"]
    rsi_yaml = tmp_path / "swe_rsi.yaml"
    rsi_yaml.write_text(yaml.safe_dump(rsi_config))
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump({"model": {"name": "openai/test", "max_input_tokens": 32000, "max_output_tokens": 4000}}))
    rsi_out = tmp_path / "rsi_run/swe-agent.trajectory.json"
    rsi_res, rsi_data = SweAgentAdapter(rsi_yaml, model_config_path=model_yaml).run(
        task_text, workdir=workspace, output=rsi_out, smoke=True
    )
    assert rsi_res["exit_status"] == "Submitted"
    system_msg = next(m["content"] for m in rsi_data["messages"] if m["role"] == "system")
    assert "verify {sheet} cell coordinates before submit" in system_msg
    assert "Check {{spreadsheet_path}} sheet names first." in system_msg

    # 2. GEPA apply_candidate compatibility on swe_agent + gepa_context + context_management + ssb-tools
    from gepa import Candidate
    candidate = Candidate("swe-cand", SEED | {"format_recovery": "Call one tool only.", "turn_state_reminder": "Verify saved file."})
    cand_path = tmp_path / "candidate.json"
    cand_path.write_text(json.dumps(candidate.record()))
    gepa_base = tmp_path / "gepa_swe_agent.yaml"
    gepa_base.write_text(yaml.safe_dump({
        "prompt_config": str((ROOT / "configs/prompts/gepa_swe.yaml").resolve()),
        "agent": {"step_limit": 20, "cost_limit": 0, "wall_time_limit_seconds": 600, "command_timeout_seconds": 60},
        "harness": {"name": "swe_agent"},
        "extensions": [
            {"name": "gepa_context", "trigger": "after_first_view_xlsx"},
            {"name": "context_management", "last_n_observations": 3, "context_compaction": {"enabled": True, "trigger_ratio": 0.8}},
            {"name": "ssb-tools"},
        ],
    }))
    gepa_config, _ = compose_config(gepa_base)
    gepa_meta = apply_candidate(gepa_config, cand_path, smoke=True)
    assert gepa_meta["sha256"] == candidate.sha256
    gepa_yaml = tmp_path / "swe_gepa_applied.yaml"
    gepa_yaml.write_text(yaml.safe_dump(gepa_config))
    gepa_out = tmp_path / "gepa_run/swe-agent.trajectory.json"
    gepa_res, gepa_data = SweAgentAdapter(gepa_yaml, model_config_path=model_yaml).run(
        task_text, workdir=workspace, output=gepa_out, smoke=True
    )
    assert gepa_res["exit_status"] == "Submitted"
    exposure_log = gepa_data["info"]["gepa_context"]["exposure_log"]
    assert sum(row["trigger_event"] == "after_first_view_xlsx" for row in exposure_log) == 1
    assert all("<state_reminder>" not in str(m.get("content")) for m in gepa_data["messages"])


def test_zero_api_key_leakage_in_dual_trajectories(tmp_path, monkeypatch):
    secret = "sk-secret-swe-agent-do-not-leak-98765"
    monkeypatch.setenv("TEST_SWE_SECRET_KEY", secret)
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump({
        "model": {
            "name": "openai/mock-swe",
            "base_url": "http://127.0.0.1:9999/v1",
            "api_key": "${TEST_SWE_SECRET_KEY}",
        }
    }))
    seen_keys = []

    def fake_completion(*, model, messages, **kwargs):
        seen_keys.append(kwargs.get("api_key"))
        cmd = "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"
        return scripted_response(model, call=("bash", {"command": cmd}), call_id="call-1", content="submit")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "swe-agent.trajectory.json"
    result, chat_data = SweAgentAdapter(ROOT / "configs/agents/swe_agent_harbor.yaml", model_config_path=model_yaml).run(
        SMOKE_TASK, workdir=workspace, output=output, smoke=False
    )

    assert result["exit_status"] == "Submitted"
    assert seen_keys == [secret]
    raw_text = (tmp_path / "swe-agent.traj").read_text()
    chat_text = output.read_text()
    assert secret not in raw_text
    assert secret not in chat_text
    assert chat_data["info"]["config"]["model"].get("api_key") is None
