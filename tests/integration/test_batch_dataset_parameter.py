import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from agent_research.agents.mini_swe.adapter import ROOT


@pytest.mark.parametrize("count", [1, 4])
def test_dataset_size_category_and_caller_relative_paths_are_not_fixed(tmp_path, count):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / ".venv/bin").mkdir(parents=True)
    interpreter = root / ".venv/bin/python"
    interpreter.write_text('#!/bin/sh\nexec ' + shlex.quote(str(ROOT / '.venv/bin/python')) + ' "$@"\n')
    interpreter.chmod(0o755)
    shutil.copyfile(ROOT / "scripts/run_spreadsheetbench_full.sh", root / "scripts/run_spreadsheetbench_full.sh")
    (root / "scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);r=out/'jobs/job/trial';r.mkdir(parents=True)
(r/'result.json').write_text(json.dumps({'exception_info':None,'verifier_result':{'rewards':{'reward':1.0}}}))
(out/'run_protocol.json').write_text(json.dumps({'run_status':'completed'}))
''')
    image = "exploration/not-installed:latest"
    dataset = tmp_path / "chosen dataset"
    for index in range(count):
        task = dataset / f"case-{index}"
        task.mkdir(parents=True)
        # No tests/config.json; category comes from optional task metadata.
        (task / "task.toml").write_text(f'[task]\nname="local/{task.name}"\n[environment]\ndocker_image="{image}"\n[metadata]\ncategory="custom-subset"\n')
    base = ["bash", str(root / "scripts/run_spreadsheetbench_full.sh"), "--model", "offline/stub"]
    missing = subprocess.run(base, cwd=tmp_path, capture_output=True, text=True)
    assert missing.returncode == 2 and "--dataset DIR is required" in missing.stderr
    empty = tmp_path / "empty"; empty.mkdir()
    invalid = subprocess.run(base + ["--dataset", "empty", "--dry-run"], cwd=tmp_path, capture_output=True, text=True)
    assert invalid.returncode != 0 and "No Harbor task directories found" in invalid.stderr
    dry = subprocess.run(base + ["--dataset", "chosen dataset", "--output", "dry results", "--dry-run"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert not (tmp_path / "dry results").exists()
    assert not list((root / "configs").rglob("*.lock.json"))
    result = subprocess.run(base + ["--dataset", "chosen dataset", "--output", "actual results", "--workers", "2"], cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "actual results/summary.json").read_text())
    assert summary["total"] == count and summary["passed"] == count
    assert all("metrics" in record for record in summary["tasks"])
    assert summary["metrics"]["input_tokens"] is None
    assert summary["metrics"]["coverage"]["input_tokens"] == 0
    config = json.loads((tmp_path / "actual results/batch_config.json").read_text())
    assert config["dataset"] == str(dataset)
    assert config["categories"] == {"custom-subset": count}
    assert "benchmark_lock" not in config and "protocol_id" not in config
    assert not list(root.rglob("*.lock.json"))
    assert not list((tmp_path / "actual results").rglob("*.lock.json"))
    # Task edits, a new image tag and a changed timeout need no regenerated lock.
    task = dataset / "case-0"
    (task / "instruction.md").write_text("edited during exploration")
    config_path = task / "task.toml"
    config_path.write_text(config_path.read_text().replace(image, "another/missing:tag"))
    changed = subprocess.run(base + ["--dataset", "chosen dataset", "--output", "changed results",
        "--command-timeout", "120"], cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert changed.returncode == 0, changed.stdout + changed.stderr
    changed_config = json.loads((tmp_path / "changed results/batch_config.json").read_text())
    assert changed_config["command_timeout"] == 120
    assert not list(root.rglob("*.lock.json"))


def test_automatic_output_path_is_reported_and_dry_run_creates_nothing(tmp_path):
    root=tmp_path/"project"
    (root/"scripts").mkdir(parents=True);(root/".venv/bin").mkdir(parents=True)
    python=root/".venv/bin/python"
    python.write_text('#!/bin/sh\nexec '+shlex.quote(str(ROOT/'.venv/bin/python'))+' "$@"\n');python.chmod(0o755)
    shutil.copyfile(ROOT/"scripts/run_spreadsheetbench_full.sh",root/"scripts/run_spreadsheetbench_full.sh")
    (root/"scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);trial=out/'jobs/job/trial';trial.mkdir(parents=True)
(trial/'result.json').write_text(json.dumps({'exception_info':None,'verifier_result':{'rewards':{'reward':1}}}))
(out/'run_protocol.json').write_text(json.dumps({'run_status':'completed'}))
''')
    task=tmp_path/"chosen dataset/case";task.mkdir(parents=True)
    (task/"task.toml").write_text('[task]\nname="case"\n')
    command=["bash",str(root/"scripts/run_spreadsheetbench_full.sh"),"--dataset","chosen dataset","--model","provider/actual-model"]
    dry=subprocess.run(command+["--dry-run"],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert dry.returncode==0,dry.stdout+dry.stderr
    preview=json.loads(dry.stdout);preview_path=Path(preview["output"])
    assert preview_path.parent==root/"results"
    assert preview_path.name.startswith("chosen-dataset_mini_swe_harbor_provider-actual-model_")
    assert len(preview_path.name.rsplit('_',1)[-1])==12
    assert not (root/"results").exists()
    actual=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=40)
    assert actual.returncode==0,actual.stdout+actual.stderr
    configs=list((root/"results").glob("*/batch_config.json"));assert len(configs)==1
    config=json.loads(configs[0].read_text())
    assert Path(config["output"])==configs[0].parent
    assert json.loads((configs[0].parent/"summary.json").read_text())["passed"]==1
