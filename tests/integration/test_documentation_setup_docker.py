"""Opt-in real Harbor setup/upload/system-prompt checks; no model API requests."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path

import pytest
import yaml

from agent_research.common.paths import ROOT

pytestmark = [pytest.mark.docker, pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1",
                                                   reason="set RUN_DOCKER_TESTS=1")]


@pytest.mark.parametrize("harness", ["mini_swe_harbor", "micro", "swe_agent_harbor"])
@pytest.mark.parametrize("enabled", [False, True])
def test_harbor_setup_installs_docs_before_both_harnesses(tmp_path, monkeypatch, harness, enabled):
    from agent_research.benchmarks import harbor_agent
    spec = importlib.util.spec_from_file_location("documentation_smoke_runner", ROOT / "scripts/run_benchmark.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    source = tmp_path / "docs"; source.mkdir()
    (source / "index.md").write_text("documentation Docker fixture\n")
    config = {"environment": {"type": "docker", "delete": True}, "n_attempts": 1,
              "n_concurrent_trials": 1, "setup": {"documentation": {
                  "enabled": enabled, "source": str(source), "target": "/opt/agent-docs/openpyxl"}}}
    profile = tmp_path / "environment.yaml"; profile.write_text(yaml.safe_dump(config))
    original = harbor_agent.inject_documentation
    checked = []
    async def inject(environment, setup, logs_dir):
        result = await original(environment, setup, logs_dir)
        if enabled:
            actual = await environment.exec("cat /opt/agent-docs/openpyxl/index.md", timeout_sec=10)
            assert actual.return_code == 0 and actual.stdout == "documentation Docker fixture\n"
        else:
            actual = await environment.exec("test ! -e /opt/agent-docs/openpyxl", timeout_sec=10)
            assert actual.return_code == 0
        checked.append(True)
        return result
    monkeypatch.setattr(harbor_agent, "inject_documentation", inject)
    output = tmp_path / "run"
    result = asyncio.run(runner.run_smoke(output, agent_config=ROOT / f"configs/agents/{harness}.yaml",
                                         environment_config=profile))
    assert result["passed"] and checked == [True]
    native = next(output.glob("jobs/*/*/agent/*.trajectory.json"))
    data = json.loads(native.read_text())
    system = next(m["content"] for m in data["messages"] if m["role"] == "system")
    assert ("/opt/agent-docs/openpyxl/index.md" in system) is enabled
    assert len(list(output.glob("jobs/*/*/agent/documentation_setup.json"))) == int(enabled)
