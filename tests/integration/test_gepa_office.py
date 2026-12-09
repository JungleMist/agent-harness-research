"""Exercise the Office workflow offline with synthetic Harbor trial files."""
import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from agent_research.common.paths import ROOT
from gepa.engine import read, save

spec = importlib.util.spec_from_file_location("office_runner", ROOT/"scripts/run_gepa_office.py")
office = importlib.util.module_from_spec(spec)
spec.loader.exec_module(office)


def test_office_search_report_and_resume(tmp_path, monkeypatch):
    data = tmp_path/"datasets"/office.NAME
    import tarfile
    for i in range(10):
        task = data/"tasks"/f"case{i}"
        (task/"environment").mkdir(parents=True)
        with tarfile.open(task/"environment/workspace.tar.gz", "w:gz"):
            pass
        (task/"task.toml").write_text(f'[metadata]\ncategory="doc"\nsource_case="case{i}"')
        (task/"instruction.md").write_text("Prepare a document.")
    (data/"dataset.toml").write_text("[dataset]\ntask_count=10")
    monkeypatch.setattr(office,"DATA",data)
    dispatched = []

    def launch(self,candidate,tasks,target):
        dispatched.extend((candidate.sha256,t) for t in tasks)
        for t in tasks:
            trial = target/"jobs"/"job"/t
            reward = 0.25 if candidate.id=="c0" else 0.75
            save(trial/"result.json",dict(task_name="workbuddy/"+t,verifier_result={"rewards":{"reward":reward}}))
            save(trial/"verifier/score.json", dict(test_status="partial_pass",reward=reward))
            save(trial/"agent/metrics.json",dict(rounds=1,input_tokens=10,output_tokens=2))
            log = [{"slots":{k:{"exposed":True} for k in candidate.slots}}]
            save(trial/"agent/mini-swe-agent.trajectory.json",
                 dict(info={"gepa_context":{"exposure_log":log}},messages=[]))

    monkeypatch.setattr(office.OfficeEvaluator,"launch",launch)
    real_reflector = office.ReflectorTransport
    monkeypatch.setattr(office,"ReflectorTransport",lambda m,a,l,s:real_reflector(m,a,l,True))
    args = Namespace(output=tmp_path/"result",workbuddy=tmp_path/"wb",dry_run=False,
                     workers=1,candidates=2,budget=24,phase="audit",
                     search_seed=42,evaluation_seed=42,gate_mode="strict",second_batch=None,
                     update_mode="targeted",budget_checkpoints=None,
                     reflector=ROOT/"configs/models/local_qwen35-9b.yaml")
    office.run(args)
    assert len(dispatched)==1
    args.phase="all"
    office.run(args)
    report = read(args.output/"paired_report.json")
    assert report["mean_delta"] == 0.5
    assert report["test_tasks"] == len(office.split_office()["test"])
    count=len(dispatched)
    office.run(args)
    assert len(dispatched)==count==len(set(dispatched))
    args.budget+=1
    with pytest.raises(ValueError, match="protocol changed"):
        office.run(args)
