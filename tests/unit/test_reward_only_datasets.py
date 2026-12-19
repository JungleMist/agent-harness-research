import json

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import paired as gepa_paired
from agent_research.optimizations.gepa_context.manifest import (
    V1_SEED_PROMPT_PATHS as GEPA_V1_PATHS,
    preset_for_prompt_path as gepa_preset_for_path,
)
from agent_research.optimizations.gepa_context.runner import summary_record as gepa_summary
from agent_research.optimizations.skillopt_context.analysis import paired as skillopt_paired
from agent_research.optimizations.skillopt_context.manifest import (
    V1_SEED_PROMPT_PATHS as SKILLOPT_V1_PATHS,
    preset_for_prompt_path as skillopt_preset_for_path,
)
from agent_research.optimizations.skillopt_context.runner import summary_record as skillopt_summary
from agent_research.prompts.spreadsheetbench import task_context
from skillopt.trainer import aggregate_scores, shared_comparison


def test_task_context_supports_spreadsheetbench_v1_script_tasks():
    instruction = (
        "Answer the sheet question.\n\nInstruction type: Sheet-Level Manipulation\n"
        "Answer position: A3:D32\nAnswer sheet: LISTS\n\n"
        "Inspect the example at /mnt/spreadsheet_data/input.xlsx. Save a reusable Python script to "
        "/mnt/spreadsheet_output/solve.py. Each case runs python solve.py INPUT.xlsx OUTPUT.xlsx. "
        "Read the first argument and write the resulting workbook to the second argument.\n"
    )
    context = task_context(instruction)
    assert context["spreadsheet_path"] == "/mnt/spreadsheet_data/input.xlsx"
    assert context["output_path"] == "/mnt/spreadsheet_output/solve.py"
    assert "python solve.py INPUT.xlsx OUTPUT.xlsx" in context["instruction"]


def test_v1_seed_prompt_paths_map_to_presets():
    for preset in ("weak", "standard", "strong"):
        assert gepa_preset_for_path(ROOT / GEPA_V1_PATHS[preset]) == preset
        assert skillopt_preset_for_path(ROOT / SKILLOPT_V1_PATHS[preset]) == preset


def test_reward_only_runner_and_analysis_paths(tmp_path):
    dataset = tmp_path / "dataset"
    task = "v1-example"
    (dataset / task).mkdir(parents=True)
    (dataset / task / "task.toml").write_text('[task]\nname = "spreadsheetbench-v1/v1-example"\n')
    (dataset / task / "instruction.md").write_text(
        "Inspect the example at /mnt/spreadsheet_data/input.xlsx. Save a reusable Python script to "
        "/mnt/spreadsheet_output/solve.py."
    )
    output = tmp_path / "run"
    trial = output / "tasks" / task / "jobs/job/trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "artifacts/submission").mkdir(parents=True)
    (trial / "artifacts/submission/solve.py").write_text("print('ok')\n")
    slots = {
        name: {"exposed": name in {"system_role", "task_framing"}}
        for name in ("system_role", "task_framing", "tool_error_recovery", "format_recovery", "turn_state_reminder")
    }
    native = {
        "messages": [{"role": "assistant", "content": "done"}],
        "info": {
            "exit_status": "Submitted",
            "gepa_context": {"exposure_log": [{"slots": slots}]},
            "skillopt_context": {"exposure_log": [{"exposed": True, "surviving_ratio": 1.0}]},
            "model_stats": {"api_calls": 1, "instance_cost": 0.0},
            "execution": {"tool_calls": 1, "tool_calls_by_name": {"Bash": 1}},
            "context_management": {"context_requests": [], "summary_usage": [], "observation_truncation": []},
        },
    }
    (trial / "agent/codebuddy.trajectory.json").write_text(json.dumps(native))
    (trial / "verifier/reward.json").write_text(json.dumps({"reward": 1, "hard_restriction": 1, "soft_restriction": 1.0}))
    item = {
        "task": task, "status": "completed",
        "rewards": {"reward": 1, "hard_restriction": 1, "soft_restriction": 1.0},
        "metrics": {"rounds": 1, "input_tokens": 10, "output_tokens": 5, "elapsed_seconds": 2.0},
    }
    gepa_score = gepa_summary(dataset, output, item, "Sheet-Level Manipulation").score
    skill_mean = skillopt_summary(dataset, output, item, "Sheet-Level Manipulation")
    assert gepa_score.reward_only and gepa_score.delivery == "delivered" and gepa_score.search_key == (1,)
    assert skill_mean.score.reward_only and skill_mean.score.delivery == "delivered"
    assert skill_mean.score.search_key == (1,)
    assert aggregate_scores([skill_mean.score]) == (1,)
    assert shared_comparison([skill_mean.score], [skill_mean.score])[1:] == ((1,), (1,))
    clusters = {"t1": "cluster-a", "t2": "cluster-b"}
    left = {"t1": gepa_score, "t2": gepa_score}
    right = {"t1": gepa_score, "t2": gepa_score}
    assert gepa_paired(left, right, clusters, n_bootstrap=20)["accuracy_mean"]["pairs"] == 0
    skill_scores = {"t1": skill_mean.score, "t2": skill_mean.score}
    assert skillopt_paired(skill_scores, skill_scores, clusters, n_bootstrap=20)["accuracy_mean"]["pairs"] == 0
