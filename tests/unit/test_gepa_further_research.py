"""Unit tests for GEPA further research upgrades (atomic grading, diagnostics, engine, runners)."""
import importlib.util
import json
from pathlib import Path
from random import Random
import shutil
from types import SimpleNamespace

import pytest

from agent_research.benchmarks.adapters.workbook_tasks import common
common.workbook_library()
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from agent_research.agents.swe_agent.model import ResearchSweModel
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.diagnostics import derive_task_visible_diagnostics
from agent_research.optimizations.gepa_context.runner import summary_record
from gepa import Candidate, EvalScore, GepaEngine, ParetoArchive, ReflectiveMutator, TaskRollout
from gepa.types import SLOT_NAMES
from sweagent.tools.tools import ToolConfig


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_atomic_grade_dual_constraint_and_target_preservation(tmp_path):
    from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (
        apply,
        equivalent,
        measure_detailed,
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws["B2"] = 100
    ws["B2"].font = Font(name="Georgia", size=12, color="1F4E79", bold=False, italic=True)
    ws["B2"].fill = PatternFill(patternType="solid", fgColor="FFFFFF")
    ws["B2"].alignment = Alignment(horizontal="right", wrap_text=True)
    ws["B2"].number_format = "$#,##0"
    other = wb.create_sheet("Rollup")
    other["A1"] = "=SUM(Metrics!B2:B2)"

    input_path = tmp_path / "input.xlsx"
    wb.save(input_path)
    spec = {
        "edits": [
            {"sheet": "Metrics", "range": "B2", "operation": "bold", "value": True},
            {"sheet": "Metrics", "range": "B2", "operation": "fill", "value": "FFFFFF00"},
        ]
    }
    expected = load_workbook(input_path)
    assert apply(expected, spec) == 2

    # Exact preservation
    good = load_workbook(input_path)
    apply(good, spec)
    assert equivalent(expected, good)
    d_good = measure_detailed(expected, good, spec)
    assert d_good["modification_accuracy"] == 1.0
    assert d_good["regression_accuracy"] == 1.0
    assert d_good["target_style_preservation"] == 1.0
    assert d_good["lost_target_attributes"] == []

    # Whole-font replacement loses Georgia/12pt/color/italic
    bad_font = load_workbook(input_path)
    apply(bad_font, spec)
    bad_font["Metrics"]["B2"].font = Font(bold=True)
    assert not equivalent(expected, bad_font)
    d_font_exp = measure_detailed(expected, bad_font, spec)
    d_font_in = measure_detailed(wb, bad_font, spec)
    assert d_font_exp["modification_accuracy"] == 1.0
    assert d_font_exp["regression_accuracy"] == 1.0
    assert d_font_exp["target_style_preservation"] == 0.0
    assert d_font_exp["lost_target_attributes"] == ["font_other_attributes"]
    assert d_font_in["target_style_preservation"] == 0.0
    assert d_font_in["lost_target_attributes"] == ["font_other_attributes"]

    # Adjacent sheet corruption
    bad_adj = load_workbook(input_path)
    apply(bad_adj, spec)
    bad_adj["Rollup"]["A1"] = 999
    d_adj = measure_detailed(expected, bad_adj, spec)
    assert d_adj["modification_accuracy"] == 1.0
    assert d_adj["regression_accuracy"] < 1.0


def test_diagnostics_require_zero_tests_directory(tmp_path):
    task_dir = tmp_path / "task-a"
    (task_dir / "environment").mkdir(parents=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Ledger"
    ws["A2"] = 10
    ws["A2"].font = Font(name="Georgia", size=12, bold=False)
    ws["B2"] = 20
    wb.save(task_dir / "environment/input.xlsx")

    # Note: NO tests/ directory exists at all!
    assert not (task_dir / "tests").exists()

    trial_dir = tmp_path / "trial"
    sub_dir = trial_dir / "jobs/job1/t1/artifacts/submission"
    sub_dir.mkdir(parents=True)

    out_wb = load_workbook(task_dir / "environment/input.xlsx")
    out_wb["Ledger"]["A2"].font = Font(bold=True)  # overwrote Georgia/12pt
    out_wb["Ledger"]["B2"] = 999  # modified non-target cell
    out_wb.save(sub_dir / "output.xlsx")

    tags = derive_task_visible_diagnostics(
        task_dir,
        trial_dir,
        "Make A2 bold on sheet Ledger.\nInput workbook: `/mnt/spreadsheet_data/input.xlsx`.",
        "delivered",
    )
    assert "target_font_other_attributes_overwritten" in tags
    assert "non_target_cells_modified" in tags
    assert derive_task_visible_diagnostics(task_dir, trial_dir, "Make A2 bold", "missing") == (
        "missing_output_workbook",
    )


def test_pareto_full_panel_and_engine_cluster_budget(tmp_path):
    c0 = Candidate("c0", dict.fromkeys(SLOT_NAMES, "seed"))
    archive = ParetoArchive(require_full_panel=True, expected_tasks=["v1", "v2"])
    assert archive.add(
        c0,
        [EvalScore("v1", "completed", 0, 0.5, 1.0), EvalScore("v2", "completed", 0, 0.5, 1.0)],
    )
    c_partial = Candidate("c1", dict(c0.slots, system_role="partial"))
    assert not archive.add(
        c_partial,
        [EvalScore("v1", "completed", 1, 1.0, 1.0), EvalScore("v2", "error", None)],
    )
    assert set(archive.rows["c0"]) == {"v1", "v2"}

    # Cluster sampling + min_paired_tasks=3 + whole-batch budget stop
    class MockEvaluator:
        def __init__(self):
            self.calls = []
            self.physical_dispatches = 0

        def evaluate(self, candidate, tasks, *, stage, seed):
            self.calls.append((candidate.id, stage, tuple(tasks)))
            self.physical_dispatches += len(tasks)
            rows = []
            for t in tasks:
                failed = stage == "train" and candidate != c0 and t in {"t1", "t5", "t2", "t6"}
                rows.append(
                    TaskRollout(
                        EvalScore(
                            t,
                            "error" if failed else "completed",
                            None if failed else float(candidate != c0),
                            0.5,
                            1.0,
                            exposed_slots=("system_role",),
                            target_style_preservation=1.0,
                        ),
                        instruction=t,
                        diagnostics=("diag_tag",) if candidate == c0 else (),
                    )
                )
            return rows

    prompts = []

    def reflect(prompt):
        prompts.append(json.loads(prompt))
        return json.dumps({"system_role": f"edit_{len(prompts)}"})

    ev = MockEvaluator()
    engine = GepaEngine(
        ev,
        ReflectiveMutator(reflect, update_mode="targeted", feedback_mode="trajectory"),
        tmp_path / "search",
        config_sha256="cfg",
        seed=42,
        max_candidates=3,
        max_eval_calls=32,
        minibatch_size=4,
        enable_merge=False,
        sample_by_cluster=True,
        min_paired_tasks=3,
        require_full_validation_panel=True,
        max_physical_dispatches=16,
    )
    train = ["t1", "t2", "t3", "t4", "t5", "t6"]
    train_clusters = {"t1": "cA", "t2": "cB", "t3": "cC", "t4": "cD", "t5": "cA", "t6": "cB"}
    best = engine.run(c0, train, ["v1", "v2"], train_clusters=train_clusters)
    assert best == c0
    state = json.loads((tmp_path / "search/search_state.json").read_text())
    r1 = state["rounds"][0]
    assert len({train_clusters[t] for t in r1["batch"]}) == 4
    assert r1["status"] == "gate_rejected"
    assert r1["rejection_reason"] == "insufficient_paired_tasks"
    assert "diag_tag" in prompts[0]["feedback"][0]["diagnostics"]


def test_swe_agent_sanitizes_unterminated_tool_call_json():
    model = ResearchSweModel(
        model_name="openai/qwen3.5-9b",
        tools=ToolConfig(use_function_calling=True, commands=[]),
        model_kwargs={"api_base": "http://127.0.0.1:8001/v1"},
        api_key="local",
    )
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "python3 <'},
                }
            ],
        },
        {"role": "user", "content": "Tool call error: Tool call arguments are not valid JSON."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_good",
                    "type": "function",
                    "function": {"name": "submit", "arguments": "{}"},
                }
            ],
        },
    ]
    prepared = model.prepare_messages_for_api(history)
    assert "tool_calls" not in prepared[2]
    assert "[Invalid JSON tool call omitted]" in prepared[2]["content"]
    assert prepared[4]["tool_calls"][0]["id"] == "call_good"


def test_smoke_single_arm_search_admission_and_final_eval(tmp_path):
    # 1. Single-arm GEPA search smoke run
    exp_mod = _load_script("run_gepa_experiment.py")
    search_out = tmp_path / "search_smoke"
    exp_mod.run(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/gepa_atomic_qwen9b_a.yaml",
            dataset=ROOT / "datasets/instructexcel-workbook-atomic",
            split_file=None,
            output=search_out,
            phase="search",
            seed_preset=None,
            workers=2,
            seeds=[42],
            dry_run=False,
            smoke=True,
            resume=False,
        )
    )
    cost = json.loads((search_out / "seed_42/A/search/search_cost.json").read_text())
    assert cost["physical_dispatches"] > 0
    assert (search_out / "seed_42/A/search/locked_candidate.json").is_file()

    # 2. Admission smoke run (9 planned executions, idempotent resume, report)
    adm_mod = _load_script("run_gepa_atomic_admission.py")
    adm_out = tmp_path / "adm_smoke"
    cal = adm_mod.calibration_module()
    adm_args = SimpleNamespace(
        experiment_config=ROOT / "configs/experiments/gepa_atomic_qwen9b_a.yaml",
        dataset=ROOT / "datasets/instructexcel-workbook-atomic",
        split_file=None,
        output=adm_out,
        workers=2,
        max_dispatches=12,
        timebox_minutes=30.0,
        max_attempts=1,
        plan_only=False,
        execute=True,
        report=True,
        smoke=True,
    )
    plan, agent_p, model_p, env_p = adm_mod.build_admission_plan(adm_args)
    locked = cal.lock_plan(adm_out / "admission_plan.json", plan)
    assert len(locked["rows"]) == 9
    adm_mod.execute_admission(adm_args, locked, agent_p, model_p, env_p, cal)
    adm_report = adm_mod.build_report(adm_args, locked, cal)
    assert adm_report["scorable_tasks"] == 8
    assert adm_report["physical_dispatches"] == 9
    assert adm_report["resume_idempotent_verified"] is True

    # 3. Final eval smoke run: distinct C0 vs C* on 16-task atomic panel
    final_mod = _load_script("run_gepa_final_eval.py")
    c_star_path = tmp_path / "c_star.json"
    c0_cand = Candidate("c0", locked["candidate"]["slots"])
    c_star = Candidate("c1", dict(c0_cand.slots, task_framing=c0_cand.slots["task_framing"] + " Check twice."))
    c_star_path.write_text(json.dumps(c_star.record()))

    arms_path = tmp_path / "arms.json"
    arms_path.write_text(json.dumps({
        "C0": {"mechanism": "A", "candidate": None},
        "C_star": {"mechanism": "A", "candidate": str(c_star_path)},
    }))
    final_out = tmp_path / "final_smoke"
    profiles = final_mod.resolve_atomic_profiles(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/gepa_atomic_qwen9b_a.yaml",
            agent_config=None,
            model_config=None,
            prompt_config=None,
            environment_config=None,
        )
    )
    arms = final_mod.load_arms("atomic", arms_path, profiles=profiles)
    fplan = final_mod.build_plan(
        "atomic",
        arms,
        "test",
        1,
        42,
        ROOT / "configs/splits/atomic_heldout_v1_panel.json",
        ROOT / "datasets/atomic-workbook-heldout-v1",
        profiles=profiles,
        max_dispatches=36,
        timebox_minutes=60.0,
    )
    assert fplan["zero_dose_deployment"] is False
    assert len(fplan["rows"]) == 32
    fplan = cal.lock_plan(final_out / "locked_plan.json", fplan)
    snaps = final_mod._snapshot_atomic_profiles(fplan, final_out)
    for row in fplan["rows"]:
        final_mod.execute_one(row, fplan, final_out, "atomic", cal, 1, snapshots=snaps, smoke=True)
    rep = final_mod.report(fplan, final_out, "atomic", cal)
    assert rep["dispatched_tasks"] == 16
    assert rep["physical_dispatches"] == 32
    assert rep["advancement_gate"] is not None
    assert rep["missing_bounds_pp"] is not None
    assert (final_out / "per_task_pairs.csv").is_file()

    # 4. Zero-dose diagnostic branch (C* == C0) -> 4 tasks * 2 = 8 dispatches
    arms_zd = tmp_path / "arms_zd.json"
    arms_zd.write_text(json.dumps({
        "C0_a": {"mechanism": "A", "candidate": None},
        "C0_b": {"mechanism": "A", "candidate": None},
    }))
    arms_zd_loaded = final_mod.load_arms("atomic", arms_zd, profiles=profiles)
    zd_plan = final_mod.build_plan(
        "atomic",
        arms_zd_loaded,
        "test",
        1,
        42,
        ROOT / "configs/splits/atomic_heldout_v1_panel.json",
        ROOT / "datasets/atomic-workbook-heldout-v1",
        profiles=profiles,
        max_dispatches=36,
        timebox_minutes=60.0,
    )
    assert zd_plan["zero_dose_deployment"] is True
    assert len(zd_plan["tasks"]) == 4
    assert len(zd_plan["rows"]) == 8
