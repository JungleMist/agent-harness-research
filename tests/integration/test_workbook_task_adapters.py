"""Offline conversion tests and opt-in real Harbor trials on tiny workbooks."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from agent_research.benchmarks.adapters.workbook_tasks import instructexcel as ie
from agent_research.benchmarks.adapters.workbook_tasks import spreadsheetbench as v1
from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import equivalent, apply
from agent_research.common.paths import ROOT
from openpyxl import Workbook, load_workbook


def options(raw, output, **kw):
    return argparse.Namespace(dataset_root=raw, output_dir=output, overwrite=False, task_ids=None, limit=None, **kw)


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    base = tmp_path_factory.mktemp("atomic-v1")
    raw = base / "raw"
    cache = raw / "workbooks"
    cache.mkdir(parents=True)
    (raw / "LICENSE").write_text("Test fixture")
    book = Workbook()
    book.active.title = "Data"
    book.active["C1"] = "=1+1"
    book.create_sheet("Other")
    rows = []
    ops = [("getFont().setBold(true)", "bold"), ("getFont().setItalic(true)", "italic"),
           ("setWrapText(true)", "wrap"), ("setHorizontalAlignment(ExcelScript.HorizontalAlignment.left)", "align left"),
           ('getFill().setColor("#FFFF00")', "fill yellow")]
    url = "https://example.org/a"
    book.save(cache / ie.cache_name(url))
    for i, (code, instruction) in enumerate(ops):
        link = url + str(i)
        shutil.copyfile(cache / ie.cache_name(url), cache / ie.cache_name(link))
        rows.append({"metadata": {"filename": link}, "input": instruction + " A1:B2 on Data",
            "output": 'function main(workbook: ExcelScript.Workbook) { let selectedSheet = workbook.getActiveWorksheet(); '
                      'selectedSheet.getRange("A1:B2").getFormat().' + code + "; }"})
    rows += [dict(rows[0], metadata={"filename":"missing"}), dict(rows[0], input="bold A1 on Data")]
    (raw / "instruct_excel_benchmark.json").write_text(json.dumps(rows))
    a = options(raw, base / "atomic", workbook_cache=cache)
    ie.prepare(a)
    folder = raw / "spreadsheet/demo"
    folder.mkdir(parents=True)
    for i in (1,2):
        w = Workbook()
        w.active["A1"] = i
        w.save(folder / f"{i}_demo_input{ ' ' if i==2 else ''}.xlsx")
        w.active["B1"] = 2*i
        w.save(folder / f"{i}_demo_answer.xlsx")
    source = {"id":"demo","spreadsheet_path":"spreadsheet/demo","instruction":"Double A1 in B1",
              "instruction_type":"Cell-Level Manipulation","answer_position":"B1"}
    (raw / "dataset.json").write_text(json.dumps([source, dict(source,id="bad",answer_position="B2:3")]))
    b = options(raw, base / "v1")
    v1.prepare(b)
    return base, a, b


def test_conversion(datasets):
    _, a, b = datasets
    for args, converter in [(a,ie.prepare),(b,v1.prepare)]:
        path = args.output_dir / "conversion_manifest.json"
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            converter(args)
        converter(argparse.Namespace(**(vars(args) | {"overwrite":True})))
        assert before == path.read_bytes()
    am = json.loads((a.output_dir / "conversion_manifest.json").read_text())
    assert am["counts"] == {"generated":5,"missing_url":1,"instruction_range_mismatch":1}
    groups = json.loads((a.output_dir / "groups.json").read_text())["groups"]
    assert len(groups) == 1
    bm = json.loads((b.output_dir / "conversion_manifest.json").read_text())
    assert bm["counts"] == {"generated":1, "invalid_range":1}
    assert bm["records"][0]["corrections"] and bm["cached_copy_baseline"]["passed"] == 0


@pytest.mark.parametrize("idx",range(5))
def test_atomic_wrong_outputs(datasets, idx):
    _, a, _ = datasets
    root = a.output_dir / f"ie-{idx:05d}"
    manifest = json.loads((a.output_dir / "conversion_manifest.json").read_text())
    spec = manifest["records"][idx]["assertion"]
    expected = load_workbook(root / "tests/expected.xlsx")
    for change in ({"range":"A1:B1"}, {"sheet":"Other"}, {"range":"A1:B3"}, {}, None):
        book = load_workbook(root / "environment/input.xlsx")
        if change is not None:
            apply(book, spec | change)
        if change == {}:
            assert equivalent(expected, book)
            book.active["C1"] = None
        assert not equivalent(expected, book)


DOCKER = pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="requires local Docker image")


@DOCKER
@pytest.mark.docker
@pytest.mark.parametrize("dataset", ["atomic","v1"])
@pytest.mark.parametrize("agent", ["oracle","nop","mini_swe","micro"])
def test_harbor(datasets, dataset, agent):
    base, a, b = datasets
    task = a.output_dir / "ie-00000" if dataset == "atomic" else b.output_dir / "v1-demo"
    output = base / f"{dataset}-{agent}"
    if agent in ("oracle", "nop"):
        cmd = [str(ROOT/".venv/bin/harbor"),"run","-p",str(task),"-a", agent,
               "--jobs-dir",str(output),"--job-name","trial"]
    else:
        cmd = [sys.executable, "scripts/run_harbor_task.py", "--task",str(task),"--output",str(output),
            "--smoke","--agent-config",f"configs/agents/{agent}.yaml",
            "--model-config","configs/models/spreadsheetbench_qwen38-27b.yaml",
            "--environment-config","configs/environments/harbor_docker_submission.yaml"]
    subprocess.run(cmd, cwd=ROOT, timeout=300, check=True)
    trial, = [p for p in output.rglob("result.json") if (p.parent / "trial.log").exists()]
    data = json.loads(trial.read_text())
    assert data["exception_info"] is None, data["exception_info"]
    assert data["verifier_result"]["rewards"]["reward"] == int(agent == "oracle")
    if agent in ("mini_swe","micro"):
        subprocess.run([sys.executable,"scripts/export_trajectories.py","--output",str(output)],cwd=ROOT,check=True)
        assert (trial.parent / "agent/trajectory.json").is_file()
        assert (output / "trajectories/index.json").is_file()
    if agent != "nop":
        artifact = "output.xlsx" if dataset=="atomic" else "solve.py"
        assert (trial.parent / "artifacts/submission" / artifact).is_file()


@DOCKER
@pytest.mark.docker
def test_same_script_partial_credit(datasets):
    base, _, b = datasets
    task = base / "crosscase"
    shutil.copytree(b.output_dir / "v1-demo", task)
    (task / "solution/solve.py").write_text("import sys, openpyxl\nw=openpyxl.load_workbook(sys.argv[1])\n"
        "w.active['B1']='=A1*2' if w.active['A1'].value==1 else 0\nw.save(sys.argv[2])\n")
    out = base / "partial"
    subprocess.run([str(ROOT/".venv/bin/harbor"),"run","-a","oracle","-p",str(task),
                    "--jobs-dir",str(out),"--job-name","test"], check=True, timeout=300)
    cases, = out.rglob("cases.json")
    assert [c["passed"] for c in json.loads(cases.read_text())["cases"]] == [True,False]
    reward = json.loads((cases.parent / "reward.json").read_text())
    assert (reward["hard_restriction"], reward["soft_restriction"]) == (0,0.5)


def test_original_value_grader_parity(datasets):
    """Compare identical artifacts with the original comparator when available."""
    import importlib.util
    from agent_research.benchmarks.adapters.workbook_tasks.v1_grade import values
    checkout = os.environ.get("SSB_V1_SOURCE")
    if not checkout:
        pytest.skip("set SSB_V1_SOURCE to check the upstream evaluator")
    module_spec = importlib.util.spec_from_file_location("ssb_original", Path(checkout)/"evaluation/evaluation.py")
    original = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(original)
    _, _, b = datasets
    tests = b.output_dir / "v1-demo/tests"
    for case in json.loads((tests/"cases.json").read_text()):
        golden = tests / case["golden"]
        for output in (golden, tests/case["input"]):
            adapted = values(golden,case["ranges"]) == values(output,case["ranges"])
            assert adapted == original.compare_workbooks(golden,output,"Cell-Level Manipulation","B1")[0]


@DOCKER
@pytest.mark.docker
def test_broken_reference_is_unscored(datasets):
    base, _, b = datasets
    task = base / "broken"
    shutil.copytree(b.output_dir / "v1-demo", task)
    (task / "tests/1-golden.xlsx").write_bytes(b"invalid reference")
    out = base / "broken-trial"
    subprocess.run([str(ROOT/".venv/bin/harbor"),"run","-a","nop","-p",str(task),
                    "--jobs-dir",str(out),"--job-name","test"],timeout=300)
    trial, = [p for p in out.rglob("result.json") if (p.parent/"trial.log").is_file()]
    assert json.loads(trial.read_text())["exception_info"] is not None
    assert not (trial.parent / "verifier/reward.json").exists()


def test_protected_overwrite(datasets, tmp_path):
    _, _, args = datasets
    manifest = args.output_dir / "conversion_manifest.json"
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="Unknown task IDs"):
        v1.prepare(argparse.Namespace(**(vars(args) | {"overwrite": True, "task_ids": ["absent"]})))
    assert manifest.read_bytes() == original
    keep = tmp_path / "unrelated"
    keep.write_text("keep me")
    with pytest.raises(FileExistsError):
        v1.prepare(argparse.Namespace(**(vars(args) | {"overwrite": True, "output_dir": tmp_path})))
    assert keep.read_text() == "keep me"


@DOCKER
@pytest.mark.docker
def test_wrong_script_output_path(datasets):
    base, _, b = datasets
    task = base / "wrong-path"
    shutil.copytree(b.output_dir / "v1-demo", task)
    (task / "solution/solve.py").write_text(
        "import shutil, sys\nfrom pathlib import Path\n"
        "shutil.copyfile(sys.argv[1], Path(sys.argv[2]).with_name('wrong.xlsx'))\n")
    out = base / "wrong-path-trial"
    subprocess.run([str(ROOT/".venv/bin/harbor"),"run","-a","oracle","-p",str(task),
                    "--jobs-dir",str(out),"--job-name","test"],check=True,timeout=300)
    cases, = out.rglob("cases.json")
    assert all(c["status"] == "missing_output" for c in json.loads(cases.read_text())["cases"])
    assert json.loads((cases.parent / "reward.json").read_text())["reward"] == 0


def test_recalculation_preserves_sheet_identity(tmp_path):
    from agent_research.benchmarks.adapters.workbook_tasks.v1_grade import recalculated_ranges

    source, refreshed = tmp_path / "before.xlsx", tmp_path / "after.xlsx"
    book = Workbook()
    book.active.title = "sheet1"
    book.create_sheet("Other")
    book.save(source)
    book.active.title = "sheet1 -1"
    book.save(refreshed)
    assert recalculated_ranges(source, refreshed, [("sheet1", "A1")]) == [("sheet1 -1", "A1")]
    with pytest.raises(KeyError):
        recalculated_ranges(source, refreshed, [("Wrong", "A1")])
    book.move_sheet("Other", offset=-1)
    book.save(refreshed)
    with pytest.raises(ValueError, match="Cannot map sheets"):
        recalculated_ranges(source, refreshed, [("sheet1", "A1")])

def test_v1_requires_landlock_when_kernel_or_container_denies_it(monkeypatch):
    import ctypes
    import errno

    from agent_research.benchmarks.adapters.workbook_tasks import case_sandbox

    class Libc:
        def syscall(self, *_args):
            ctypes.set_errno(errno.EPERM)
            return -1

    monkeypatch.setattr(case_sandbox.ctypes, "CDLL", lambda *_args, **_kwargs: Libc())
    with pytest.raises(OSError, match="Landlock ABI probe failed") as error:
        case_sandbox.require_landlock()
    assert error.value.errno == errno.EPERM


@pytest.mark.parametrize(("method", "instruction", "operation"), [
    ("getFormat().getFont().setSize(14)", "Set font size to 14 on B1", "sz"),
    ("getFormat().getFont().setUnderline(ExcelScript.RangeUnderlineStyle.single)",
     "Underline B1", "u"),
    ('setNumberFormatLocal("0.00%")', "Apply percentage format to B1", "percent"),
    ('setValue("April")', "Enter April in B1", "value"),
    ('setFormulaLocal("=SUM(A1:A3)")', "Write the sum of A1:A3 in B1", "formula"),
])
def test_expanded_workbook_tasks(tmp_path, method, instruction, operation):
    raw = tmp_path / "raw"
    cache = raw / "workbooks"
    cache.mkdir(parents=True)
    (raw / "LICENSE").write_text("fixture")
    book = Workbook()
    book.active.title = "Data"
    book.active["A1"] = 5
    url = "https://example.com/workbook"
    book.save(cache / ie.cache_name(url))
    script = ('function main(workbook: ExcelScript.Workbook) { let selectedSheet = '
              'workbook.getActiveWorksheet(); selectedSheet.getRange("B1").' + method + '; }')
    record = dict(metadata={"filename": url}, input=instruction, output=script)
    (raw / "instruct_excel_benchmark.json").write_text(json.dumps([
        record, dict(record, input=instruction + " on SheetXYZ")]))
    args = options(raw, tmp_path / "out", workbook_cache=cache)
    ie.prepare(args, formulas=operation == "formula")
    manifest = json.loads((args.output_dir / "conversion_manifest.json").read_text())
    accepted, rejected = manifest["records"]
    assert accepted["assertion"]["operation"] == operation
    assert rejected["reason"] == "ambiguous_or_conflicting_sheet"
    expected = load_workbook(args.output_dir / "ie-00000/tests/expected.xlsx")
    assert not equivalent(expected, book)
    assert apply(book, accepted["assertion"]) and equivalent(expected, book)
