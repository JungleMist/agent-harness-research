import asyncio
import json
from types import SimpleNamespace
import pytest
import yaml
from agent_research.benchmarks.harbor_agent import ResearchMiniSweAgent
from harbor.models.agent.context import AgentContext



@pytest.mark.parametrize("steps,exit_status", [(8, "Submitted"), (1, "LimitsExceeded")])
def test_configured_timeout_reaches_bridge_and_limits_allow_grading(tmp_path, steps, exit_status):
    class Environment:
        def __init__(self): self.timeouts = []
        async def exec(self, command, cwd=None, timeout_sec=None):
            self.timeouts.append(timeout_sec)
            output = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n" if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command else ""
            return SimpleNamespace(stdout=output, stderr="", return_code=0)
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump({"agent": {"system_template": "bash", "instance_template": "{{ task }}", "step_limit": steps}, "environment": {"timeout": 120}}))
    async def run():
        env, context = Environment(), AgentContext()
        agent = ResearchMiniSweAgent(logs_dir=tmp_path / "logs", config_path=str(config), smoke=True)
        await agent.setup(env)
        await agent.run("engineering test", env, context)
        assert env.timeouts[1:] and all(t == 120 for t in env.timeouts[1:])
        assert context.metadata["exit_status"] == exit_status
        native = json.loads((tmp_path / "logs/mini-swe-agent.trajectory.json").read_text())
        assert native["info"]["config"]["environment"]["timeout"] == 120
    asyncio.run(run())


@pytest.mark.parametrize("command_timeout", [60, 120])
def test_single_task_accepts_current_files_and_changes_during_run(tmp_path, monkeypatch, command_timeout):
    import importlib.util
    from agent_research.agents.mini_swe.adapter import ROOT

    spec = importlib.util.spec_from_file_location("spreadsheet_task_runner", ROOT / "scripts/run_harbor_task.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    task = tmp_path / "new-task"
    task.mkdir()
    (task / "task.toml").write_text('[task]\nname="new-task"\n[environment]\ndocker_image="uninstalled:test"\n')
    instruction = task / "instruction.md"
    instruction.write_text("current instruction")
    output = tmp_path / "output"
    model_config = tmp_path / "model.yaml"
    model_config.write_text(yaml.safe_dump({"model": {"name": "openai/test", "temperature": 0.3,
                                                      "top_p": 1, "top_k": 20}}))

    async def job_run():
        started = json.loads((output / "run_protocol.json").read_text())
        assert started["run_status"] == "running"
        # Exploration permits edits after dispatch, without a post-run drift rejection.
        instruction.write_text("edited while running")
        (task / "task.toml").write_text('[task]\nname="new-task"\n[environment]\ndocker_image="changed:test"\n')
        return SimpleNamespace(trial_results=[])

    async def create(config):
        assert config.tasks[0].path == task.resolve()
        assert config.artifacts[0].source == "/mnt/spreadsheet_output"
        override = yaml.safe_load((output / "mini_swe.override.yaml").read_text())
        assert override["agent"]["command_timeout_seconds"] == command_timeout
        assert override["model"]["temperature"] == 0.3
        assert override["model"]["top_k"] == 20
        return SimpleNamespace(run=job_run, job_dir=config.jobs_dir/"job", add_hook=lambda *args: None)

    monkeypatch.setattr(runner, "Job", SimpleNamespace(create=create))
    assert asyncio.run(runner.run(task, output, "offline/stub", 8, 60, command_timeout,
                                  smoke=True, model_config=model_config)) == []
    record = json.loads((output / "run_protocol.json").read_text())
    assert record["run_status"] == "completed"
    assert record["command_timeout"] == command_timeout
    assert record["engineering_smoke"] is True
    assert not any("benchmark" in key or "lock" in key for key in record)
    assert not list(tmp_path.rglob("*.lock.json"))
