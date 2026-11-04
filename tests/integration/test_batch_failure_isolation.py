"""Exercise real batch Bash dispatch with stub agents; no model API calls."""
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from agent_research.agents.mini_swe.adapter import ROOT


@pytest.mark.parametrize("workers", [1, 4])
def test_task_failures_do_not_stop_dispatch_or_summary(tmp_path, workers):
    image = "exploration/not-installed:latest"
    root = tmp_path
    (root / "scripts").mkdir()
    (root / ".venv/bin").mkdir(parents=True)
    real_python = shlex.quote(str(ROOT / ".venv/bin/python"))
    wrapper = root / ".venv/bin/python"
    wrapper.write_text(f'''#!/bin/sh
if [ "$1" = "-" ]; then
  case "${{2-}}" in
    */debugging-006) exit 255;;
    */debugging-007) {real_python} "$@"; printf 'broken json' > "$2/status.json"; exit 0;;
  esac
fi
exec {real_python} "$@"
''')
    wrapper.chmod(0o755)
    shutil.copyfile(ROOT / "scripts/run_spreadsheetbench_full.sh", root / "scripts/run_spreadsheetbench_full.sh")
    (root / "scripts/run_harbor_task.py").write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);(out/'attempted').write_text('yes');name=Path(a.task).name
if name=='debugging-000':raise SystemExit(255)
if name=='debugging-001':raise SystemExit(137)
if name=='debugging-003':raise SystemExit(0)
r=out/'jobs/job/trial';r.mkdir(parents=True)
if name=='debugging-002':
 (r/'result.json').write_text('broken json');raise SystemExit(0)
reward=0.0 if name=='template-000' else 1.0
(r/'result.json').write_text(json.dumps({'exception_info':{'exception_message':'test infrastructure exception'} if name=='debugging-004' else None,'verifier_result':{'rewards':{'reward':reward}}}))
(out/'run_protocol.json').write_text(json.dumps({'run_status':'running' if name=='debugging-005' else 'completed'}))
''')
    dataset = root / "datasets/spreadsheetbench-v2"
    for category, count, prefix in (("Debugging", 100, "debugging"), ("Financial_Model", 100, "financial-model"), ("Template", 97, "template")):
        for index in range(count):
            task = dataset / f"{prefix}-{index:03}"
            (task / "tests").mkdir(parents=True)
            (task / "task.toml").write_text(f'[task]\nname="ssb/{task.name}"\n[environment]\ndocker_image="{image}"\n')
            (task / "tests/config.json").write_text(json.dumps({"category": category}))
    output = root / "results/batch"
    result = subprocess.run(["bash", str(root / "scripts/run_spreadsheetbench_full.sh"),
        "--dataset", str(dataset), "--model", "offline/stub", "--workers", str(workers), "--output", str(output)],
        cwd=root, capture_output=True, text=True, timeout=180)
    assert result.returncode == 1, result.stdout + result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["total"] == 297
    assert summary["passed"] == 288
    assert summary["failed"] == 1
    assert summary["errors"] == 8
    assert summary["dispatcher_exit"] == 0
    assert len(list(output.glob("tasks/*/attempted"))) == 297
    assert json.loads((output / "tasks/template-096/status.json").read_text())["status"] == "passed"
    assert len((output / "error_tasks.txt").read_text().splitlines()) == 8
    assert (output / "failed_tasks.txt").read_text().splitlines() == ["template-000"]
