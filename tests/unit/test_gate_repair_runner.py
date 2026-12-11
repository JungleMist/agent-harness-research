import collections
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_research.common.paths import ROOT
from gepa import Candidate
from gepa.engine import BudgetReached
from agent_research.optimizations.gepa_context.manifest import SEED
from agent_research.optimizations.gepa_context.runner import ReflectorTransport


def load_runner():
    spec = importlib.util.spec_from_file_location("gate_repair_final_runner", ROOT / "scripts/run_gepa_final_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profiles(runner):
    return runner.resolve_atomic_profiles(SimpleNamespace(
        experiment_config=ROOT / "configs/experiments/gepa_gate_seed43_qwen9b.yaml",
        agent_config=None, model_config=None, prompt_config=None, environment_config=None,
    ))


def write_split(tmp_path, task_ids):
    source = json.loads((ROOT / "configs/splits/atomic_heldout_v1_panel.json").read_text())
    split = {
        "panel_provenance": "unit_fixture", "train": [], "test": task_ids,
        "h3_panel": task_ids, "tasks": {task: source["tasks"][task] for task in task_ids},
    }
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    return path


def test_same_c0_with_different_repair_mechanism_is_not_zero_dose(tmp_path):
    runner = load_runner()
    c0 = Candidate("c0", dict(SEED))
    arms = {"B": {"candidate": c0, "mechanism": "A"}, "R": {"candidate": c0, "mechanism": "R"}}
    split = write_split(tmp_path, ["awh-font-01", "awh-fill-01", "awh-align-01", "awh-dual-01"])
    plan = runner.build_plan(
        "atomic", arms, "test", 1, 42, split, ROOT / "datasets/atomic-workbook-heldout-v1",
        profiles=profiles(runner), max_dispatches=8, timebox_minutes=30,
    )
    assert not plan["zero_dose_deployment"]
    assert len(plan["rows"]) == 8
    assert "configs/agents/gepa_swe_repair.yaml" in plan["profile_sha256"]
    orders = collections.Counter(
        tuple(row["arm"] for row in sorted(
            (item for item in plan["rows"] if item["task"] == task),
            key=lambda item: item["planned_order_within_task"],
        )) for task in plan["tasks"]
    )
    assert orders == {("B", "R"): 2, ("R", "B"): 2}


def test_three_arm_final_plan_balances_all_six_orders(tmp_path):
    runner = load_runner()
    c0 = Candidate("c0", dict(SEED))
    changed = Candidate("g", dict(SEED, system_role="changed"))
    arms = {
        "B": {"candidate": c0, "mechanism": "A"},
        "G": {"candidate": changed, "mechanism": "A"},
        "R": {"candidate": c0, "mechanism": "R"},
    }
    tasks = [f"awh-{layer}-{index}" for layer in ("font", "fill", "align", "dual") for index in ("02", "03", "04")]
    split = write_split(tmp_path, tasks)
    plan = runner.build_plan(
        "atomic", arms, "test", 1, 42, split, ROOT / "datasets/atomic-workbook-heldout-v1",
        profiles=profiles(runner), max_dispatches=40, timebox_minutes=60,
    )
    assert len(plan["rows"]) == 36
    orders = collections.Counter(
        tuple(row["arm"] for row in sorted(
            (item for item in plan["rows"] if item["task"] == task),
            key=lambda item: item["planned_order_within_task"],
        )) for task in plan["tasks"]
    )
    assert len(orders) == 6
    assert set(orders.values()) == {2}


def test_any_missing_preservation_makes_advancement_uncertain(tmp_path):
    runner = load_runner()
    c0 = Candidate("c0", dict(SEED))
    changed = Candidate("g", dict(SEED, system_role="changed"))
    arms = {"B": {"candidate": c0, "mechanism": "A"}, "G": {"candidate": changed, "mechanism": "A"}}
    tasks = [f"awh-{layer}-{index}" for layer in ("font", "fill", "align", "dual") for index in ("02", "03", "04")]
    split = write_split(tmp_path, tasks)
    plan = runner.build_plan(
        "atomic", arms, "test", 1, 42, split, ROOT / "datasets/atomic-workbook-heldout-v1",
        profiles=profiles(runner), max_dispatches=28, timebox_minutes=60,
    )
    calibration = runner.calibration_module()
    out = tmp_path / "report"
    for row in plan["rows"]:
        reward = 1.0 if row["arm"] == "G" and row["task"] in {"awh-font-02", "awh-fill-02"} else 0.0
        result = {
            "task_id": row["task"], "status": "completed", "reward": reward,
            "modification_accuracy": 1.0, "regression_accuracy": 1.0,
            "steps": 1, "input_tokens": 1, "output_tokens": 1, "wall_seconds": 1.0,
            "cost": None, "exposed_slots": [], "delivery": "delivered", "exit_status": "Submitted",
            "exposure_measured": True, "truncated": False,
            "target_style_preservation": None if row["arm"] == "G" and row["task"] == "awh-align-02" else 1.0,
            "outcome_category": "strict_pass" if reward else "wrong_result",
        }
        ledger = dict(row, attempts=[], result=result)
        path = out / "executions" / row["execution_id"] / "ledger.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ledger))
    report = runner.report(plan, out, "atomic", calibration)
    gate = report["advancement_gates"]["G-B"]
    assert gate["net_strict_pass_gain"] == 2
    assert gate["uncertain"]
    assert not gate["passed"]
    assert gate["preservation_missing_tasks"] == ["G:awh-align-02"]


def test_reflector_hard_call_cap_precedes_transport(tmp_path):
    reflector = ReflectorTransport(None, None, tmp_path / "calls.json", True, max_calls=1)
    assert reflector('{"slots": {"system_role": "x"}}')
    with pytest.raises(BudgetReached, match="reflection_request_budget_exhausted"):
        reflector('{"slots": {"system_role": "x"}}')
    assert len(reflector.calls) == 1
