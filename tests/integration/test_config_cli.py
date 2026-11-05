"""CLI composition uses scripted local responses or stub Harbor jobs; no API/Docker."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import yaml
from agent_research.agents.mini_swe.adapter import ROOT, MiniSweAdapter


def profiles(root):
    root.mkdir(parents=True)
    values = [
        {"agent": {"step_limit": 7,"wall_time_limit_seconds": 71,"cost_limit":0},"environment":{"timeout":23}},
        {"model": {"name":"offline/composed", "base_url":"http://localhost/v1", "api_key":"composition-test-secret", "request_timeout":42, "temperature":0.4, "top_p":0.75}},
        {"prompts": {"system_template":"Selected CLI prompt", "instance_template":"TASK {{ task }}"}},
    ]
    paths=[root/name for name in ("agent.yaml","model.yaml","prompt.yaml")]
    for path,value in zip(paths,values):path.write_text(yaml.safe_dump(value))
    return paths


def test_local_cli_uses_separate_profiles_and_renders_task(tmp_path):
    paths=profiles(tmp_path/"selected profiles")
    trace=tmp_path/"trace.json"
    command=[sys.executable,str(ROOT/"scripts/run_agent.py"),"--smoke","--workdir",str(tmp_path),"--output",str(trace)]
    for flag,path in zip(("--agent-config","--model-config","--prompt-config"),paths):command.extend((flag,str(path)))
    completed=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert completed.returncode==0,completed.stderr
    data=json.loads(trace.read_text())
    assert data["messages"][0]["content"]=="Selected CLI prompt"
    assert data["messages"][1]["content"].startswith("TASK ")
    assert "composition-test-secret" not in trace.read_text()


def test_batch_forwards_caller_relative_profiles_and_uses_profile_budgets(tmp_path):
    paths=profiles(tmp_path/"selected profiles")
    root=tmp_path/"fake project"
    (root/"scripts").mkdir(parents=True);(root/".venv/bin").mkdir(parents=True)
    wrapper=root/".venv/bin/python"
    wrapper.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' "$@"\n');wrapper.chmod(0o755)
    shutil.copyfile(ROOT/"scripts/run_spreadsheetbench_full.sh",root/"scripts/run_spreadsheetbench_full.sh")
    (root/"scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('task','output','model','agent-config','model-config','prompt-config','steps','wall-time','command-timeout'):p.add_argument('--'+name)
a=p.parse_args();out=Path(a.output);trial=out/'jobs/job/trial';trial.mkdir(parents=True)
(out/'received.json').write_text(json.dumps(vars(a)))
(trial/'result.json').write_text(json.dumps({'exception_info':None,'verifier_result':{'rewards':{'reward':1}}}))
(out/'run_protocol.json').write_text(json.dumps({'run_status':'completed'}))
''')
    task=tmp_path/"dataset/task";task.mkdir(parents=True)
    (task/"task.toml").write_text('[task]\nname="task"\n')
    command=["bash",str(root/"scripts/run_spreadsheetbench_full.sh"),"--dataset","dataset","--output","result"]
    for flag,path in zip(("--agent-config","--model-config","--prompt-config"),paths):command.extend((flag,str(path.relative_to(tmp_path))))
    completed=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=40)
    assert completed.returncode==0,completed.stdout+completed.stderr
    received=json.loads((tmp_path/"result/tasks/task/received.json").read_text())
    assert [received[k] for k in ("agent_config","model_config","prompt_config")]==list(map(str,paths))
    assert (received["model"],received["steps"],received["wall_time"],received["command_timeout"])==("offline/composed","7","71","23")
    config=json.loads((tmp_path/"result/batch_config.json").read_text())
    assert config["config_sources"]["prompts"]["path"]==str(paths[2])
    assert "composition-test-secret" not in (tmp_path/"result/batch_config.json").read_text()


def test_harbor_launcher_composes_safe_snapshot_and_explicit_budgets(tmp_path,monkeypatch):
    paths=profiles(tmp_path/"selected profiles")
    spec=importlib.util.spec_from_file_location("composed_harbor_runner",ROOT/"scripts/run_harbor_task.py")
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    output=tmp_path/"output";task=tmp_path/"task";task.mkdir()
    (task/"task.toml").write_text('[task]\nname="task"\n')
    async def create(config):
        kwargs=config.agents[0].kwargs
        saved=Path(kwargs["config_path"])
        assert "composition-test-secret" not in saved.read_text()
        # This exercises the same snapshot loader used by ResearchMiniSweAgent.
        adapter=MiniSweAdapter(saved)
        assert adapter.resolve_model_config()["api_key"]=="composition-test-secret"
        assert adapter.config["agent"]["system_template"]=="Selected CLI prompt"
        assert adapter.config["agent"]["step_limit"]==9
        assert adapter.config["agent"]["wall_time_limit_seconds"]==71
        assert adapter.config["agent"]["command_timeout_seconds"]==23
        assert adapter.config["model"]["temperature"]==0.4
        assert adapter.config["model"]["top_p"]==0.75
        async def run():return SimpleNamespace(trial_results=[])
        return SimpleNamespace(run=run, job_dir=config.jobs_dir/"job", add_hook=lambda *args: None)
    monkeypatch.setattr(runner,"Job",SimpleNamespace(create=create))
    previous={key for key in os.environ if key.startswith("MSWEA_RUN_KEY_")}
    asyncio.run(runner.run(task,output,None,9,None,agent_config=paths[0],model_config=paths[1],prompt_config=paths[2]))
    assert {key for key in os.environ if key.startswith("MSWEA_RUN_KEY_") }==previous
    record=json.loads((output/"run_protocol.json").read_text())
    assert (record["model"],record["steps"],record["wall_time"],record["command_timeout"])==("offline/composed",9,71,23)
    assert record["config_sources"]["model"]["path"]==str(paths[1])
    assert "composition-test-secret" not in (output/"run_protocol.json").read_text()
