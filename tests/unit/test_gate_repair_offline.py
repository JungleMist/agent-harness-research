import json
from copy import copy
from pathlib import Path

import pytest

from gepa.gates import evaluate_atomic_gate, evaluate_deployment_gate
from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from agent_research.optimizations.post_submission_repair.checker import (
    check_workbook,
    parse_instruction,
)


def score(reward=0.0, modification=0.0, regression=1.0, preservation=1.0):
    return {
        "status": "completed",
        "reward": reward,
        "modification_accuracy": modification,
        "regression_accuracy": regression,
        "target_style_preservation": preservation,
    }


def pair(task, parent, child):
    return {"task_id": task, "parent": parent, "child": child}


def test_gate_boundary_modification_improvement_with_preservation_passes():
    rows = [
        pair("a", score(), score(modification=1.0)),
        pair("b", score(), score()),
        pair("c", score(), score()),
    ]
    result = evaluate_atomic_gate(rows)
    assert result["decision"] == "accept"
    assert result["corrected_modification_delta"] > 0


def test_gate_boundary_all_ties_reject():
    rows = [pair(task, score(), score()) for task in "abc"]
    result = evaluate_atomic_gate(rows)
    assert result["decision"] == "reject"
    assert result["reasons"] == ["continuous_delta_not_positive"]


def test_gate_boundary_strict_net_win_passes_and_negative_rejects():
    rows = [
        pair("a", score(), score(reward=1.0, modification=1.0)),
        pair("b", score(), score()),
        pair("c", score(), score()),
    ]
    assert evaluate_atomic_gate(rows)["decision"] == "accept"
    inverted = [pair(row["task_id"], row["child"], row["parent"]) for row in rows]
    result = evaluate_atomic_gate(inverted)
    assert result["decision"] == "reject"
    assert result["reasons"] == ["strict_net_negative"]


def test_gate_missing_preservation_suspends_without_shrinking_denominator():
    rows = [pair(task, score(), score()) for task in "abc"]
    rows[0]["child"]["target_style_preservation"] = None
    result = evaluate_atomic_gate(rows)
    assert result["decision"] == "suspend"
    assert result["incomplete_preservation_tasks"] == ["a"]


def test_gate_positive_partial_modification_is_zeroed_for_damaged_target():
    rows = [
        pair("a", score(), score(modification=1.0, preservation=0.0)),
        pair("b", score(), score(modification=0.2)),
        pair("c", score(), score(modification=0.2)),
    ]
    result = evaluate_atomic_gate(rows)
    assert result["decision"] == "reject"
    assert "target_style_preservation_drop" in result["reasons"]
    rows[0]["parent"]["target_style_preservation"] = 0.0
    result = evaluate_atomic_gate(rows)
    assert result["corrected_task_metrics"][0]["corrected_modification_delta"] == 0.0


def test_retention_only_rule_allows_c2_like_improvement_with_zero_to_zero_preservation():
    rows = [
        pair("a", score(preservation=0.0), score(modification=1.0, preservation=0.0)),
        pair("b", score(reward=1.0, modification=1.0), score(reward=1.0, modification=1.0)),
        pair("c", score(reward=1.0, modification=1.0), score(reward=1.0, modification=1.0)),
    ]
    assert evaluate_atomic_gate(rows, mode="retention_only")["decision"] == "accept"


def test_deployment_gate_requires_candidate_change_and_full_validation():
    comparison = {
        "shared_tasks": 6,
        "wins": 1,
        "losses": 0,
        "child_target_style_preservation": 0.96,
        "ref_target_style_preservation": 1.0,
        "child_non_target_preservation": 0.97,
        "ref_non_target_preservation": 1.0,
    }
    assert evaluate_deployment_gate("new", "base", comparison)["admitted"]
    assert not evaluate_deployment_gate("base", "base", comparison)["admitted"]
    comparison["child_target_style_preservation"] = 0.94
    assert not evaluate_deployment_gate("new", "base", comparison)["admitted"]


def make_input(path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet["A1"] = "target"
    sheet["A1"].font = Font(name="Arial", size=12, color="FF112233")
    sheet["B1"] = 3
    other = book.create_sheet("Summary")
    other["B2"] = "=Data!B1*2"
    book.save(path)


def test_checker_passes_semantically_correct_dual_edit(tmp_path):
    source, output = tmp_path / "input.xlsx", tmp_path / "output.xlsx"
    make_input(source)
    book = load_workbook(source)
    cell = book["Data"]["A1"]
    font = copy(cell.font)
    font.bold = True
    cell.font = font
    cell.fill = PatternFill("solid", fgColor="FFFF00")
    book.save(output)
    instruction = "On sheet Data, make A1 bold (true) and apply solid yellow (#FFFF00) fill while preserving existing font name, size, color, borders, alignment, number format, and Summary formulas.\nInput workbook: `input.xlsx`."
    report = check_workbook(instruction, source, output)
    assert report["status"] == "pass"
    assert report["feedback"] is None


def test_checker_distinguishes_incomplete_target_and_same_cell_damage(tmp_path):
    source, output = tmp_path / "input.xlsx", tmp_path / "output.xlsx"
    make_input(source)
    instruction = "On sheet Data, make A1 bold (true) and apply solid yellow (#FFFF00) fill while preserving font name, size, color, and Summary formulas."
    book = load_workbook(source)
    book.save(output)
    incomplete = check_workbook(instruction, source, output)
    assert incomplete["status"] == "fail"
    assert "target_not_completed" in incomplete["issue_counts"]

    cell = book["Data"]["A1"]
    cell.font = Font(name="Calibri", size=11, bold=True)
    cell.fill = PatternFill("solid", fgColor="FFFF00")
    book.save(output)
    damaged = check_workbook(instruction, source, output)
    assert damaged["status"] == "fail"
    assert "target_non_target_attribute_changed" in damaged["issue_counts"]
    assert "target_not_completed" not in damaged["issue_counts"]
    font_issue = next(issue for issue in damaged["issues"] if issue["attribute"] == "font_other_attributes")
    assert font_issue["expected"]["name"] == "Arial"
    assert font_issue["observed"]["name"] == "Calibri"


def test_checker_locates_side_formula_damage_and_handles_bad_delivery(tmp_path):
    source, output = tmp_path / "input.xlsx", tmp_path / "output.xlsx"
    make_input(source)
    book = load_workbook(source)
    book["Summary"]["B2"] = "=Data!B1*3"
    book.save(output)
    instruction = "Apply bold to A1 on Data"
    report = check_workbook(instruction, source, output)
    assert any(issue["attribute"] == "formula" and issue["sheet"] == "Summary" for issue in report["issues"]), report["issues"]
    assert check_workbook(instruction, source, tmp_path / "missing.xlsx")["status"] == "missing_output"
    output.write_text("not an xlsx")
    assert check_workbook(instruction, source, output)["status"] == "invalid_output"


def test_checker_is_conservative_on_ambiguous_target(tmp_path):
    source, output = tmp_path / "input.xlsx", tmp_path / "output.xlsx"
    make_input(source)
    book = load_workbook(source)
    book.save(output)
    report = check_workbook("Make the workbook nicer.", source, output)
    assert report["status"] == "undecidable"
    assert not report["should_repair"]


def test_visible_instruction_parser_covers_all_existing_atomic_tasks():
    root = Path(__file__).parents[2]
    for dataset in ("instructexcel-workbook-atomic", "atomic-workbook-dev-supplement-v1"):
        for task in (root / "datasets" / dataset).glob("*"):
            if not (task / "instruction.md").exists():
                continue
            book = load_workbook(task / "environment/input.xlsx", read_only=True)
            parsed = parse_instruction((task / "instruction.md").read_text(), book.sheetnames)
            assert parsed["edits"], task.name


def test_revealed_panel_instruction_parser_covers_only_01_cases():
    root = Path(__file__).parents[2] / "datasets/atomic-workbook-heldout-v1"
    for layer in ("font", "fill", "align", "dual"):
        task = root / f"awh-{layer}-01"
        book = load_workbook(task / "environment/input.xlsx", read_only=True)
        parsed = parse_instruction((task / "instruction.md").read_text(), book.sheetnames)
        assert parsed["edits"], task.name
