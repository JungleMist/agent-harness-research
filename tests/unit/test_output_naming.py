import asyncio
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from agent_research.agents.mini_swe.adapter import ROOT
from agent_research.common import output as naming


def load(script):
    spec=importlib.util.spec_from_file_location("output_naming_"+script,ROOT/"scripts"/(script+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_default_contains_resolved_names_and_beijing_minute(tmp_path):
    output=naming.default_output_directory("spreadsheetbench-v2","mini_swe_harbor","openai/qwen3.8-27b",
        results_root=tmp_path,now=datetime(2026,10,31,0,4,59,tzinfo=timezone.utc))
    assert output==tmp_path/"spreadsheetbench-v2_mini_swe_harbor_openai-qwen3.8-27b_202610310804"
    assert not output.exists()


def test_names_cannot_escape_results_and_long_unicode_names_stay_unique(tmp_path):
    now=datetime(2026,10,31,8,4)
    output=naming.default_output_directory("../测试 数据","../../agent","provider/../../model\nname",results_root=tmp_path,now=now)
    assert output.parent==tmp_path and "/" not in output.name and "\n" not in output.name
    first=naming.default_output_directory("数据"*100,"agent"*100,"model"*100,results_root=tmp_path,now=now)
    second=naming.default_output_directory("数据"*100+"异","agent"*100,"model"*100,results_root=tmp_path,now=now)
    assert len(first.name.encode())<=255 and first!=second


def test_same_minute_collision_refuses_to_modify_existing_run(tmp_path,monkeypatch):
    monkeypatch.setattr(naming,"ROOT",tmp_path)
    fixed=tmp_path/"results/fixed"
    monkeypatch.setattr(naming,"default_output_directory",lambda *_,**__:fixed)
    first=naming.create_output_directory(None,dataset="data",agent="agent",model="model")
    (first/"keep.txt").write_text("original")
    with pytest.raises(FileExistsError,match="specify --output"):
        naming.create_output_directory(None,dataset="data",agent="agent",model="model")
    assert (first/"keep.txt").read_text()=="original"
    assert naming.create_output_directory(tmp_path/"explicit",dataset="data",agent="agent",model="model")==tmp_path/"explicit"


def test_local_cli_omitted_output_uses_run_directory(tmp_path,monkeypatch,capsys):
    import sys
    monkeypatch.setattr(naming,"ROOT",tmp_path)
    runner=load("run_agent")
    monkeypatch.setattr(sys,"argv",["run_agent.py","--smoke","--workdir",str(tmp_path)])
    assert runner.main()==0
    result=json.loads(capsys.readouterr().out)
    trace=Path(result["output"])
    assert trace.parent.parent==tmp_path/"results" and trace.name=="trajectory.json"
    assert re.fullmatch(r"local-smoke_mini_swe_openai-harness-smoke_\d{12}",trace.parent.name)
    assert json.loads(trace.read_text())["info"]["engineering_smoke"]


def test_single_task_naming_uses_dataset_agent_and_cli_model(tmp_path,monkeypatch):
    monkeypatch.setattr(naming,"ROOT",tmp_path)
    runner=load("run_harbor_task")
    original=naming.default_output_directory
    monkeypatch.setattr(naming,"default_output_directory",lambda *a,**k:original(*a,now=datetime(2026,10,31,8,4),**k))
    task=tmp_path/"chosen-dataset/task-one";task.mkdir(parents=True)
    observed=[]
    async def create(config):
        observed.append(config.jobs_dir.parent)
        assert config.agents[0].model_name=="openai/selected-model"
        async def run():return SimpleNamespace(trial_results=[])
        return SimpleNamespace(run=run, job_dir=config.jobs_dir/"job", add_hook=lambda *args: None)
    monkeypatch.setattr(runner,"Job",SimpleNamespace(create=create))
    asyncio.run(runner.run(task,None,"openai/selected-model",None,None))
    assert re.fullmatch(r"chosen-dataset_mini_swe_harbor_openai-selected-model_\d{12}",observed[0].name)
    record=json.loads((observed[0]/"run_protocol.json").read_text())
    assert record["output_dir"]==str(observed[0])
    with pytest.raises(FileExistsError):asyncio.run(runner.run(task,None,"openai/selected-model",None,None))
    assert len(observed)==1


def test_generated_harbor_smoke_naming_uses_scripted_model(tmp_path,monkeypatch):
    monkeypatch.setattr(naming,"ROOT",tmp_path)
    runner=load("run_benchmark")
    async def create(config):
        async def run():return SimpleNamespace(trial_results=[SimpleNamespace(exception_info=None,verifier_result=SimpleNamespace(rewards={"reward":1.0}))])
        return SimpleNamespace(job_dir=config.jobs_dir/"job",run=run,add_hook=lambda *args: None)
    monkeypatch.setattr(runner,"Job",SimpleNamespace(create=create))
    summary=asyncio.run(runner.run_smoke(None))
    output=Path(summary["output_dir"])
    assert output.parent==tmp_path/"results"
    assert re.fullmatch(r"harbor-smoke_mini_swe_openai-harness-smoke_\d{12}",output.name)
    assert summary["passed"] and (output/"summary.json").exists()
