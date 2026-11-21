"""Check multi-metric Harbor rewards and legacy binary-only task results."""
import json
import shlex
import shutil
import subprocess

import pytest
from agent_research.agents.mini_swe.adapter import ROOT


def test_batch_preserves_partial_scores_and_uses_explicit_metric_denominators(tmp_path):
    root = tmp_path
    (root / "scripts").mkdir()
    (root / ".venv/bin").mkdir(parents=True)
    interpreter = root / ".venv/bin/python"
    interpreter.write_text('#!/bin/sh\nexec ' + shlex.quote(str(ROOT / '.venv/bin/python')) + ' "$@"\n')
    interpreter.chmod(0o755)
    shutil.copyfile(ROOT / "scripts/run_spreadsheetbench_full.sh", root / "scripts/run_spreadsheetbench_full.sh")
    (root / "scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);name=Path(a.task).name
if name=='missing':raise SystemExit(0)
rewards={'reward':0.0,'regression_accuracy':0.9568,'modification_accuracy':0.3699}
if name=='pass':rewards={key:1.0 for key in rewards}
if name=='legacy':rewards={'reward':1.0}
if name=='invalid':rewards['regression_accuracy']=1.2
if name=='nan':rewards['modification_accuracy']=float('nan')
r=out/'jobs/job/trial';r.mkdir(parents=True)
(r/'result.json').write_text(json.dumps({'exception_info':None,'verifier_result':{'rewards':rewards}}))
(out/'run_protocol.json').write_text(json.dumps({'run_status':'completed'}))
''')
    dataset = root / "dataset"
    for name in ("pass", "partial", "legacy", "invalid", "nan", "missing"):
        task = dataset / name
        task.mkdir(parents=True)
        (task / "task.toml").write_text('[task]\nname="' + name + '"\n')
    output = root / "results"
    result = subprocess.run(["bash", str(root / "scripts/run_spreadsheetbench_full.sh"),
        "--dataset", str(dataset), "--model", "offline/stub", "--output", str(output), "--workers", "2"],
        cwd=root, capture_output=True, text=True, timeout=90)
    assert result.returncode == 1, result.stdout + result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert (summary['total'], summary['passed'], summary['failed'], summary['errors']) == (6, 2, 1, 3)
    metrics = summary['accuracy_metrics']
    assert metrics['regression_accuracy']['scored_tasks'] == 2
    assert metrics['regression_accuracy']['mean'] == pytest.approx((1 + 0.9568) / 2)
    assert metrics['modification_accuracy']['scored_tasks'] == 2
    assert metrics['modification_accuracy']['mean'] == pytest.approx((1 + 0.3699) / 2)
    partial = json.loads((output / 'tasks/partial/status.json').read_text())
    assert partial['status'] == 'failed' and partial['reward'] == 0
    assert partial['regression_accuracy'] == 0.9568
    assert partial['modification_accuracy'] == 0.3699
    assert json.loads((output / 'tasks/legacy/status.json').read_text())['status'] == 'passed'


def test_shell_runner_scores_repeated_format_error_like_python_launcher(tmp_path):
    root = tmp_path
    (root / "scripts").mkdir()
    (root / ".venv/bin").mkdir(parents=True)
    interpreter = root / ".venv/bin/python"
    interpreter.write_text('#!/bin/sh\nexec ' + shlex.quote(str(ROOT / '.venv/bin/python')) + ' "$@"\n')
    interpreter.chmod(0o755)
    shutil.copyfile(ROOT / "scripts/run_spreadsheetbench_full.sh", root / "scripts/run_spreadsheetbench_full.sh")
    (root / "scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);name=Path(a.task).name
# micro: current protocol; legacy: protocol written before harness selection (mini default).
display={'micro':'micro harness','legacy':'mini-SWE-agent','mismatch':'micro harness'}[name]
protocol={'run_status':'completed'}
if name!='legacy':protocol['composition']={'harness':'mini_swe' if name=='mismatch' else 'micro'}
r=out/'jobs/job/trial';r.mkdir(parents=True)
(r/'result.json').write_text(json.dumps({'agent_result':{'metadata':{'exit_status':'RepeatedFormatError'}},
    'exception_info':{'exception_type':'RuntimeError','exception_message':display+' exited with RepeatedFormatError'},
    'verifier_result':None}))
(out/'run_protocol.json').write_text(json.dumps(protocol))
''')
    dataset = root / "dataset"
    for name in ("micro", "legacy", "mismatch"):
        task = dataset / name
        task.mkdir(parents=True)
        (task / "task.toml").write_text('[task]\nname="' + name + '"\n')
    output = root / "results"
    result = subprocess.run(["bash", str(root / "scripts/run_spreadsheetbench_full.sh"),
        "--dataset", str(dataset), "--model", "offline/stub", "--output", str(output), "--workers", "1"],
        cwd=root, capture_output=True, text=True, timeout=90)
    summary = json.loads((output / "summary.json").read_text())
    assert (summary['total'], summary['failed'], summary['errors']) == (3, 2, 1), result.stdout + result.stderr
    for name in ("micro", "legacy"):
        status = json.loads((output / f'tasks/{name}/status.json').read_text())
        assert (status['status'], status['reward']) == ('failed', 0.0)
        assert (status['model_failure'], status['reward_source']) == ('RepeatedFormatError', 'model_failure')
    # A message that does not match the selected harness stays an infrastructure error.
    assert json.loads((output / 'tasks/mismatch/status.json').read_text())['status'] == 'error'
