"""Scripted engineering checks; no model API is called."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import uuid

import pytest
import yaml
from agent_research.agents.mini_swe.adapter import ROOT
from agent_research.agents.mini_swe.extensions import SpreadsheetModel, ScriptedSpreadsheetModel
from agent_research.benchmarks.harbor_agent import ResearchMiniSweAgent
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory

TASK="Repair the workbook.\n\nInput workbook: `/input.xlsx`.\nSave the completed workbook to `/output/result.xlsx`.\n"


def test_summary_usage_reaches_harbor_and_atif_totals(tmp_path,monkeypatch):
    monkeypatch.setattr(SpreadsheetModel,"count_tokens",lambda self,items:sum(len(str(x.get("content",""))) for x in items))
    original=ScriptedSpreadsheetModel._request
    def request(self,messages,**kwargs):
        result=original(self,messages,**kwargs)
        if kwargs.get("_summary"):
            result.usage.prompt_tokens=11;result.usage.completion_tokens=4;result.usage.total_tokens=15
        return result
    monkeypatch.setattr(ScriptedSpreadsheetModel,"_request",request)
    model=tmp_path/"model.yaml"
    model.write_text(yaml.safe_dump({"model":{"name":"openai/test","max_input_tokens":10000,"max_output_tokens":4000}}))
    class Environment:
        async def exec(self,command,cwd=None,timeout_sec=None):
            output=("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n" if command.endswith("; submit") else
                    "" if command=="test -d /workspace" or "import base64,json,pathlib;" in command else "RAW OUTPUT\n"+"x"*2000)
            return SimpleNamespace(stdout=output,stderr="",return_code=0)
    async def run():
        agent=ResearchMiniSweAgent(logs_dir=tmp_path/"logs",smoke=True,
            config_path=str(ROOT/"configs/agents/spreadsheetbench_swe.yaml"),model_config_path=str(model))
        context=AgentContext();env=Environment()
        await agent.setup(env);await agent.run(TASK,env,context)
        native=json.loads((tmp_path/"logs/mini-swe-agent.trajectory.json").read_text())
        atif=Trajectory.model_validate_json((tmp_path/"logs/trajectory.json").read_text())
        summaries=native["info"]["baseline"]["summary_usage"]
        assert summaries and context.n_input_tokens==len(summaries)*11 and context.n_output_tokens==len(summaries)*4
        assert atif.final_metrics.total_prompt_tokens==context.n_input_tokens
        assert atif.final_metrics.total_completion_tokens==context.n_output_tokens
        assert atif.extra["baseline"]["context_compaction"]
        assert context.metadata["summary_calls"]==len(summaries)
    asyncio.run(run())


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS")!="1",reason="requires existing spreadsheet benchmark image")
def test_real_harbor_spreadsheet_tools_and_submission():
    output=ROOT/"results"/("pytest-spreadsheet-baseline-"+uuid.uuid4().hex[:8])
    command=[sys.executable,str(ROOT/"scripts/run_harbor_task.py"),"--smoke",
        "--task",str(ROOT/"datasets/mini-dataset/debugging-01-02"),"--output",str(output),
        "--agent-config",str(ROOT/"configs/agents/spreadsheetbench_swe.yaml"),
        "--model-config",str(ROOT/"configs/models/spreadsheetbench_qwen38-27b.yaml")]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=240)
    assert result.returncode==0,result.stdout+result.stderr
    trials=list(output.glob("jobs/*/*/result.json"));assert len(trials)==1
    trial=json.loads(trials[0].read_text())
    assert trial["exception_info"] is None
    assert trial["verifier_result"]["rewards"]["reward"] in (0,1)
    native=json.loads((trials[0].parent/"agent/mini-swe-agent.trajectory.json").read_text())
    assert native["info"]["engineering_smoke"] and native["info"]["exit_status"]=="Submitted"
    names={m["tool_calls"][0]["function"]["name"] for m in native["messages"] if m.get("tool_calls")}
    assert names=={"bash","view_xlsx","submit"}
    observations=[m for m in native["messages"] if m.get("role")=="tool"]
    assert any("Sheets: [" in m["content"] for m in observations)
    assert any("Data range:" in m["content"] for m in observations)
    assert list((trials[0].parent/"artifacts/workbooks").glob("*.xlsx"))
    Trajectory.model_validate_json((trials[0].parent/"agent/trajectory.json").read_text())
    assert json.loads((output/"run_protocol.json").read_text())["harness"]=="spreadsheetbench_swe"
