"""Offline acceptance for independent execution IDs and resume semantics."""
import importlib.util

import pytest

from agent_research.benchmarks import harbor_dataset
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
from gepa import Candidate
from gepa.engine import read, save
from gepa.types import SLOT_NAMES, EvalScore

spec = importlib.util.spec_from_file_location("office_runner", ROOT / "scripts/run_gepa_office.py")
office = importlib.util.module_from_spec(spec)
spec.loader.exec_module(office)
cal_spec = importlib.util.spec_from_file_location("calibration_runner",
                                                  ROOT / "scripts/run_gepa_calibration.py")
calibration = importlib.util.module_from_spec(cal_spec)
cal_spec.loader.exec_module(calibration)

TASKS = ["template-01-01", "template-01-02"]
MANIFEST = {"tasks": {t: {"category": "Template"} for t in TASKS}}
C0 = Candidate("c0", dict.fromkeys(SLOT_NAMES, "x"))


def test_harbor_execution_id_dispatches_twice_and_resumes_once(tmp_path, monkeypatch):
    calls = []

    async def launch(dataset, path, *, task_names, **kwargs):
        calls.append((str(path), kwargs.get("eval_seed")))
        for task in task_names:
            (path / "tasks" / task / "jobs" / "job" / task).mkdir(parents=True, exist_ok=True)
        save(path / "summary.json", {"tasks": [
            dict(task=task, status="completed", rewards={"reward": 0.5}, metrics={})
            for task in task_names
        ]})
        return read(path / "summary.json")

    monkeypatch.setattr(harbor_dataset, "run_dataset", launch)
    common = dict(dataset=ROOT / "datasets/mini-dataset", output=tmp_path,
                  manifest=MANIFEST, agent=None, model=None, workers=1, smoke=False)
    first = HarborGepaEvaluator(**common, execution_id="r1", evaluation_seed=42)
    second = HarborGepaEvaluator(**common, execution_id="r2", evaluation_seed=42)
    first.evaluate(C0, TASKS, stage="calibration", seed=43)
    second.evaluate(C0, TASKS, stage="calibration", seed=43)
    assert len(calls) == 2
    assert calls[0] != calls[1]
    assert {c[1] for c in calls} == {42}
    first.evaluate(C0, TASKS, stage="calibration", seed=43)
    assert len(calls) == 2


def test_office_execution_id_dispatches_twice_and_resumes_once(tmp_path, monkeypatch):
    dispatched = []
    task = "test-office-task"
    task_dir = tmp_path / "tasks" / task
    task_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text("An Office fixture.")
    monkeypatch.setattr(office, "DATA", tmp_path)

    def launch(self, candidate, tasks, target, dry=False):
        dispatched.extend((str(target), t) for t in tasks)
        for task in tasks:
            trial = target / "jobs" / "job" / task
            save(trial / "result.json", dict(task_name="workbuddy/" + task,
                                             verifier_result={"rewards": {"reward": 0.25}}))
            save(trial / "verifier/score.json", dict(test_status="partial_pass", reward=0.25))
            save(trial / "agent/metrics.json", dict(rounds=1, input_tokens=10, output_tokens=2))
            log = [{"slots": {k: {"exposed": True} for k in candidate.slots}}]
            save(trial / "agent/mini-swe-agent.trajectory.json",
                 dict(info={"gepa_context": {"exposure_log": log}}, messages=[]))

    monkeypatch.setattr(office.OfficeEvaluator, "launch", launch)
    split = {"tasks": {task: {"category": "doc", "cluster": "case", "source": "case"}}}
    common = dict(wb=tmp_path / "wb", output=tmp_path / "out", split=split, workers=1)
    first = office.OfficeEvaluator(**common, execution_id="r1")
    second = office.OfficeEvaluator(**common, execution_id="r2")
    rows = [first.evaluate(C0, [task], stage="calibration", seed=42)]
    rows.append(second.evaluate(C0, [task], stage="calibration", seed=42))
    assert len(dispatched) == 2
    assert dispatched[0][0] != dispatched[1][0]
    assert {r[0].score.reward for r in rows} == {0.25}
    first.evaluate(C0, [task], stage="calibration", seed=42)
    assert len(dispatched) == 2


def test_office_failed_attempt_is_retained(tmp_path, monkeypatch):
    def launch(self, candidate, tasks, target, dry=False):
        raise RuntimeError("infra down")

    monkeypatch.setattr(office.OfficeEvaluator, "launch", launch)
    split = {"tasks": {"case": {"category": "doc", "cluster": "case", "source": "case"}}}
    evaluator = office.OfficeEvaluator(tmp_path / "wb", tmp_path / "out", split, 1,
                                       execution_id="r1")
    with pytest.raises(RuntimeError, match="infra down"):
        evaluator.evaluate(C0, ["case"], stage="calibration", seed=42)
    assert (tmp_path / "out" / "trials" / (C0.sha256 + "-r1")).is_dir()


def test_calibration_ledger_dispatches_by_execution_id_and_resumes(tmp_path, monkeypatch):
    dispatched = []

    def fake_dispatch(dataset, row, run_dir):
        dispatched.append(row["execution_id"])
        return EvalScore(row["task"], "completed", 0.5, 0.2, 0.8, delivery="delivered")

    def fake_extract(dataset, execution_dir):
        return dict(trial_path=str(execution_dir / "trial.json"),
                    trial_started_at=f"start-{execution_dir.name}",
                    run_protocol=str(execution_dir / "run_protocol.json"),
                    model_requests=[], model_request_count=1)

    monkeypatch.setattr(calibration, "dispatch", fake_dispatch)
    monkeypatch.setattr(calibration, "extract_record", fake_extract)
    common = dict(dataset="ssb2", task="t", cluster="c", repeat=1, block=1, within_block=1,
                  mechanism="B:after_first_bash", scoring_protocol="P-SSB-1",
                  candidate_sha256=C0.sha256, evaluation_seed=42)
    first = dict(common, execution_id="cal-ssb2-t-r1")
    second = dict(common, execution_id="cal-ssb2-t-r2")
    one = calibration.run_one(first, tmp_path, 1)
    two = calibration.run_one(second, tmp_path, 1)
    assert one["result"]["reward"] == two["result"]["reward"] == 0.5
    assert dispatched == ["cal-ssb2-t-r1", "cal-ssb2-t-r2"]
    calibration.run_one(first, tmp_path, 1)
    assert dispatched == ["cal-ssb2-t-r1", "cal-ssb2-t-r2"]
    assert len(read(tmp_path / "executions" / first["execution_id"] / "ledger.json")["attempts"]) == 1


def test_calibration_ledger_keeps_failed_then_successful_attempt(tmp_path, monkeypatch):
    state = {"fail": True}
    paths = []

    def fake_dispatch(dataset, row, run_dir):
        paths.append(run_dir)
        if state["fail"]:
            raise RuntimeError("temporary infra")
        return EvalScore(row["task"], "completed", 0.4, 0.1, 0.9, delivery="delivered")

    monkeypatch.setattr(calibration, "dispatch", fake_dispatch)
    monkeypatch.setattr(calibration, "extract_record",
                        lambda dataset, execution_dir: dict(trial_path="trial", trial_started_at="ts"))
    row = dict(dataset="office", task="t", cluster="c", repeat=1, block=1, within_block=1,
               mechanism="after_first_bash", scoring_protocol="P-OFF-1",
               candidate_sha256=C0.sha256, evaluation_seed=42, execution_id="cal-office-t-r1")
    ledger = calibration.run_one(row, tmp_path, 1)
    assert ledger["result"] is None and ledger["attempts"][0]["status"] == "infra_failed"
    state["fail"] = False
    ledger = calibration.run_one(row, tmp_path, 2)
    assert ledger["result"]["reward"] == 0.4
    assert [a["status"] for a in ledger["attempts"]] == ["infra_failed", "completed"]
    assert [path.name for path in paths] == ["attempt-0001", "attempt-0002"]


def test_external_artifact_and_failed_extraction_keep_score(tmp_path, monkeypatch):
    def evaluate(attempt_dir):
        save(attempt_dir / "result.json", {"task_name": "fixture/t"})
        return EvalScore("t", "completed", 0.5)

    row = dict(task="t", execution_id="id", candidate_sha256=C0.sha256)
    ok = calibration.run_attempt(row, tmp_path / "ok", "office", evaluate)
    assert ok["attempts"][0]["artifacts"]["trial_path"] == str(
        tmp_path / "ok/attempt-0001/result.json"
    )

    def broken_artifacts(*args):
        raise ValueError("bad provenance")

    monkeypatch.setattr(calibration, "extract_record", broken_artifacts)
    ledger = calibration.run_attempt(row, tmp_path / "error", "office", evaluate)
    assert ledger["result"]["reward"] == 0.5
    assert "bad provenance" in ledger["attempts"][0]["artifact_error"]
    with pytest.raises(ValueError, match="candidate_sha256"):
        calibration.run_attempt(dict(row, candidate_sha256="changed"), tmp_path / "error",
                                "office", evaluate)


def test_locked_plan_refuses_changed_candidate(tmp_path):
    path = tmp_path / "plan.json"
    original = {"candidate_sha256": C0.sha256, "parents": ("parent",)}
    assert calibration.lock_plan(path, original) == original
    with pytest.raises(ValueError, match="Plan changed"):
        calibration.lock_plan(path, {"candidate_sha256": "changed"})
    assert calibration.lock_plan(path, original) == dict(original, parents=["parent"])


def test_office_subject_serializes_only_the_requested_seed():
    model = {"temperature": 0, "max_output_tokens": 200, "api_key": "fixture"}
    assert office.subject_params(model, 42) == {"temperature": 0, "max_output_tokens": 200,
                                                "seed": 42}
    assert office.subject_params(model, None) == {"temperature": 0, "max_output_tokens": 200}


def test_first_pair_writes_failed_acceptance_for_missing_artifacts(tmp_path):
    first = dict(task="t", dataset="office", execution_id="r1")
    second = dict(first, execution_id="r2")
    save(tmp_path / "executions/r1/ledger.json",
         dict(first, attempts=[{"artifacts": None}], result=None))
    with pytest.raises(ValueError, match="First-pair acceptance failed"):
        calibration.verify_first_pair({"executions": [first, second]}, tmp_path, "office")
    result = read(tmp_path / "prepare/cache_acceptance/first_pair_office.json")
    assert not result["checks"]["office"]["completed"]


def test_contrast_uses_only_matching_repeats():
    rows = [dict(task="a", repeat=repeat, arm=arm, result={"reward": score})
            for repeat, arm, score in [(1, "a", 0.25), (1, "b", 0.5), (2, "a", 1)]]
    deltas, repeats = calibration.paired_contrast(rows, {"a": -1, "b": 1}, "reward")
    assert deltas == {"a": 0.25}
    assert repeats == 1
