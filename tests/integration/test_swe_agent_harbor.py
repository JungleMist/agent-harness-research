"""Integration tests for SWE-agent harness: host smoke, simulated Harbor, trajectory export, and opt-in Docker."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
import yaml
from harbor.agents.factory import AgentFactory
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory

from agent_research.agents.swe_agent.model import SmokeSweModel
from agent_research.benchmarks.harbor_agent import ResearchSweAgent
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK


def _install_openpyxl_stub(pylib: Path) -> Path:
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
    def __init__(self, title="Sheet1"):
        self.title = title
        self.sheet_state = "visible"
        self.max_row = 1
        self.max_column = 1
        self._cells = {(1, 1): _Cell(1, 1, "value")}
    def iter_rows(self):
        return [[self._cells[(1, 1)]]]
    def cell(self, row, column):
        return self._cells.get((row, column), _Cell(row, column, None))

class _Workbook:
    def __init__(self):
        self.sheetnames = ["Sheet1"]
        self._sheets = {"Sheet1": _Sheet("Sheet1")}
    def __getitem__(self, name):
        return self._sheets[name]
    def close(self):
        pass

def load_workbook(path, data_only=False):
    return _Workbook()
'''
    )
    (pkg / "utils.py").write_text("def get_column_letter(n): return chr(ord('A') + n - 1)\n")
    return pylib


class TemporaryTestEnvironment:
    """Simulated Harbor environment running commands in a local temporary workspace."""

    def __init__(self, workspace: Path, *, env_vars: dict[str, str] | None = None):
        self.workspace = workspace
        self.env_vars = dict(env_vars or {})
        self.calls: list[tuple[str, str | None]] = []

    async def exec(self, command, cwd=None, timeout_sec=None):
        self.calls.append((command, cwd))
        if command == "test -d /workspace":
            return SimpleNamespace(stdout="", stderr="", return_code=0)
        env = os.environ.copy()
        env.update(self.env_vars)
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=self.workspace,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_sec)
        return SimpleNamespace(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)


def test_host_cli_smoke_swe_agent(tmp_path):
    output = tmp_path / "host-smoke/swe-agent.trajectory.json"
    workdir = tmp_path / "workspace"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_agent.py"),
            "--smoke",
            "--agent-config",
            str(ROOT / "configs/agents/swe_agent_harbor.yaml"),
            "--workdir",
            str(workdir),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (workdir / "smoke.txt").read_text() == "harbor-mini-ok\n"
    assert (tmp_path / "host-smoke/swe-agent.traj").is_file()
    native = json.loads(output.read_text())
    assert native["info"]["exit_status"] == "Submitted"
    assert native["info"]["engineering_smoke"] is True
    assert native["trajectory_format"] == "swe-agent-chat-1"
    summary = json.loads((tmp_path / "host-smoke/summary.json").read_text())
    assert summary["exit_status"] == "Submitted"
    assert summary["metrics"]["tool_calls_by_name"] == {"bash": 3}


def test_simulated_harbor_plain_task_and_discovery(tmp_path):
    discovered = AgentFactory.create_agent_from_import_path(
        "agent_research.benchmarks.harbor_agent:ResearchSweAgent",
        logs_dir=tmp_path / "disc",
        smoke=True,
    )
    assert isinstance(discovered, ResearchSweAgent)
    assert discovered.name() == "research-swe-agent"

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    trial_dir = tmp_path / "jobs/job-1/smoke-task__abc"
    logs_dir = trial_dir / "agent"
    env = TemporaryTestEnvironment(workspace)

    async def run():
        agent = ResearchSweAgent(
            logs_dir=logs_dir,
            smoke=True,
            config_path=str(ROOT / "configs/agents/swe_agent_harbor.yaml"),
        )
        context = AgentContext()
        await agent.setup(env)
        await agent.run(SMOKE_TASK, env, context)
        return context

    context = asyncio.run(run())
    assert (workspace / "smoke.txt").read_bytes() == b"harbor-mini-ok\n"
    assert context.metadata["exit_status"] == "Submitted"
    assert context.metadata["engineering_smoke"] is True
    assert (logs_dir / "swe-agent.traj").is_file()
    native = json.loads((logs_dir / "swe-agent.trajectory.json").read_text())
    atif = Trajectory.model_validate_json((logs_dir / "trajectory.json").read_text())
    assert atif.agent.name == "swe-agent"
    assert native["info"]["swe_agent_version"] == atif.agent.version
    assert atif.extra["observation_metadata"]["status"] == "enriched"
    metrics = json.loads((logs_dir / "metrics.json").read_text())
    assert metrics["tool_calls_by_name"] == {"bash": 3}

    (trial_dir / "result.json").write_text(json.dumps({
        "trial_name": "smoke-task__abc",
        "task_name": "smoke-task",
        "verifier_result": {"rewards": {"reward": 1.0}},
        "exception_info": None,
    }))
    exported = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_trajectories.py"), "--output", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    index = json.loads((tmp_path / "trajectories/index.json").read_text())
    assert index["task_count"] == 1 and index["trajectory_count"] == 1
    task_export = json.loads((tmp_path / "trajectories/smoke-task.json").read_text())
    assert task_export["attempts"][0]["format"] == "atif"
    assert task_export["attempts"][0]["rewards"] == {"reward": 1.0}


@pytest.mark.parametrize("agent_config_name", ["swe_agent_ssb.yaml", "swe_agent_ssb_compact.yaml"])
def test_simulated_harbor_spreadsheet_tasks_and_export(tmp_path, monkeypatch, agent_config_name):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copy2(ROOT / "datasets/mini-dataset/debugging-01-02/environment/input.xlsx", workspace / "input.xlsx")
    pylib = _install_openpyxl_stub(tmp_path / "pylib")
    env = TemporaryTestEnvironment(workspace, env_vars={"PYTHONPATH": str(pylib)})

    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump({
        "model": {
            "name": "openai/test",
            "max_input_tokens": 6000,
            "max_output_tokens": 4000,
        }
    }))
    monkeypatch.setattr(
        SmokeSweModel,
        "count_tokens",
        lambda self, history: sum(len(str(m.get("content", ""))) for m in history),
    )

    task_text = (
        "Inspect and copy the workbook.\n\n"
        f"Input workbook: `{workspace / 'input.xlsx'}`.\n"
        f"Save the completed workbook to `{workspace / 'output/result.xlsx'}`.\n"
    )
    trial_dir = tmp_path / "jobs/job-1/ssb-task__xyz"
    logs_dir = trial_dir / "agent"

    async def run():
        agent = ResearchSweAgent(
            logs_dir=logs_dir,
            smoke=True,
            config_path=str(ROOT / "configs/agents" / agent_config_name),
            model_config_path=str(model_yaml),
        )
        context = AgentContext()
        await agent.setup(env)
        await agent.run(task_text, env, context)
        return context

    context = asyncio.run(run())
    assert context.metadata["exit_status"] == "Submitted"
    assert (workspace / "output/result.xlsx").is_file()
    assert (logs_dir / "swe-agent.traj").is_file()
    native = json.loads((logs_dir / "swe-agent.trajectory.json").read_text())
    atif = Trajectory.model_validate_json((logs_dir / "trajectory.json").read_text())
    assert atif.agent.name == "swe-agent"
    assert atif.extra["observation_metadata"]["status"] == "enriched"
    assert "ssb-tools" in native["info"] and "ssb-tools" in atif.extra
    tool_names = {c["function"]["name"] for m in native["messages"] for c in (m.get("tool_calls") or [])}
    assert tool_names == {"bash", "view_xlsx", "submit"}
    if agent_config_name == "swe_agent_ssb_compact.yaml":
        assert "context_management" in native["info"] and "context_management" in atif.extra
    else:
        assert "context_management" not in native["info"]

    (trial_dir / "result.json").write_text(json.dumps({
        "trial_name": "ssb-task__xyz",
        "task_name": "ssb-task",
        "verifier_result": {"rewards": {"reward": 0}},
        "exception_info": None,
    }))
    exported = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_trajectories.py"), "--output", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    task_export = json.loads((tmp_path / "trajectories/ssb-task.json").read_text())
    assert task_export["attempts"][0]["trajectory"]["agent"]["name"] == "swe-agent"


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="set RUN_DOCKER_TESTS=1")
def test_real_harbor_docker_swe_agent_smoke():
    output = ROOT / "results" / ("pytest-swe-docker-" + uuid.uuid4().hex[:8])
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_benchmark.py"),
                "--smoke",
                "--agent-config",
                str(ROOT / "configs/agents/swe_agent_harbor.yaml"),
                "--output",
                str(output),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        assert completed.returncode == 0, completed.stdout
        summary = json.loads((output / "summary.json").read_text())
        assert summary["passed"] is True
        assert summary["harness"] == "swe_agent"
        assert summary["n_trials"] == 1
        trial = next(output.glob("jobs/*/*/result.json")).parent
        assert (trial / "agent/swe-agent.traj").is_file()
        assert (trial / "agent/swe-agent.trajectory.json").is_file()
        atif = Trajectory.model_validate_json((trial / "agent/trajectory.json").read_text())
        assert atif.agent.name == "swe-agent"
    finally:
        shutil.rmtree(output, ignore_errors=True)


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="set RUN_DOCKER_TESTS=1")
def test_real_harbor_docker_swe_agent_spreadsheet_task():
    task_toml = (ROOT / "datasets/mini-dataset/debugging-01-02/task.toml").read_text()
    image_line = next((line for line in task_toml.splitlines() if "docker_image" in line), "")
    image = image_line.split("=", 1)[1].strip().strip('"').strip("'") if "=" in image_line else ""
    if image:
        inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
        if inspect.returncode != 0:
            pytest.skip(f"SpreadsheetBench task image {image!r} is not available locally")

    output = ROOT / "results" / ("pytest-swe-ssb-docker-" + uuid.uuid4().hex[:8])
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_harbor_task.py"),
                "--smoke",
                "--task",
                str(ROOT / "datasets/mini-dataset/debugging-01-02"),
                "--output",
                str(output),
                "--agent-config",
                str(ROOT / "configs/agents/swe_agent_ssb_compact.yaml"),
                "--model-config",
                str(ROOT / "configs/models/spreadsheetbench_qwen38-27b.yaml"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        trials = list(output.glob("jobs/*/*/result.json"))
        assert len(trials) == 1
        trial = json.loads(trials[0].read_text())
        assert trial["exception_info"] is None
        agent_dir = trials[0].parent / "agent"
        assert (agent_dir / "swe-agent.traj").is_file()
        native = json.loads((agent_dir / "swe-agent.trajectory.json").read_text())
        assert native["info"]["engineering_smoke"] and native["info"]["exit_status"] == "Submitted"
        names = {c["function"]["name"] for m in native["messages"] for c in (m.get("tool_calls") or [])}
        assert names == {"bash", "view_xlsx", "submit"}
        assert list((trials[0].parent / "artifacts/workbooks").glob("*.xlsx"))
        atif = Trajectory.model_validate_json((agent_dir / "trajectory.json").read_text())
        assert atif.agent.name == "swe-agent"
        assert json.loads((output / "run_protocol.json").read_text())["harness"] == "swe_agent"
    finally:
        shutil.rmtree(output, ignore_errors=True)
