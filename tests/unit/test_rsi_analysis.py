"""scripts/analyze_rsi_online.py: pairing rules, resampling intervals and outcome classification."""
import importlib.util
import math

import pytest

from agent_research.common.paths import ROOT


def analysis():
    spec = importlib.util.spec_from_file_location("analyze_rsi_online", ROOT / "scripts/analyze_rsi_online.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(task, status="completed", exit_status="Submitted", model_failure=None, **rewards):
    return {"task": task, "status": status, "exit_status": exit_status, "model_failure": model_failure,
            "rewards": rewards or None, "metrics": {}}


def test_pairs_follow_the_declared_missing_value_rule():
    module = analysis()
    control = [row("a-1-1", reward=0.0, modification_accuracy=0.2, regression_accuracy=0.9),
               row("b-1-1", reward=0.0), row("c-1-1", status="error")]
    rsi = [row("a-1-1", reward=1.0, modification_accuracy=1.0, regression_accuracy=1.0),
           row("b-1-1", reward=0.0, modification_accuracy=0.5, regression_accuracy=0.5),
           row("c-1-1", reward=1.0), row("d-1-1", reward=0.0)]
    # Complete cases only: b lacks a verifier metric in the control stream; c and d are unpaired.
    assert module.pairs(control, rsi, "modification_accuracy", zero_fill=False) == [("a-1-1", 0.2, 1.0)]
    assert module.pairs(control, rsi, "reward", zero_fill=False) == [("a-1-1", 0.0, 1.0), ("b-1-1", 0.0, 0.0)]
    filled = module.pairs(control, rsi, "modification_accuracy", zero_fill=True)
    assert filled == [("a-1-1", 0.2, 1.0), ("b-1-1", 0.0, 0.5)]


def test_intervals_are_deterministic_and_bracket_the_point_estimate():
    module = analysis()
    deltas = [(f"t-{i}-1", 0.1 * (i % 3)) for i in range(40)]
    task, family = module.mean_interval(deltas), module.mean_interval(deltas, by_family=True)
    assert task == module.mean_interval(deltas) and family == module.mean_interval(deltas, by_family=True)
    estimate = 0.1 * (sum(i % 3 for i in range(40)) / 40)
    assert task[0] <= estimate <= task[1] and family[0] <= estimate <= family[1]
    assert task[0] == task[1] == 0.0 or task[0] < task[1]
    assert module.mean_interval([]) is None


def test_constant_differences_give_degenerate_intervals():
    module = analysis()
    assert module.mean_interval([("a-1-1", 0.0), ("a-1-2", 0.0)]) == [0.0, 0.0]
    assert module.mean_interval([("a-1-1", 0.25), ("b-1-1", 0.25)]) == [0.25, 0.25]


def test_sign_test_matches_the_exact_binomial_tail():
    module = analysis()
    assert module.sign_test({"control_only_pass": 0, "rsi_only_pass": 0}) == 1.0
    assert module.sign_test({"control_only_pass": 1, "rsi_only_pass": 1}) == 1.0
    expected = min(1.0, 2 * sum(math.comb(8, i) for i in range(2)) / 2 ** 8)
    assert module.sign_test({"control_only_pass": 7, "rsi_only_pass": 1}) == pytest.approx(expected)


@pytest.mark.parametrize("item, expected", [
    (row("t", reward=1.0), "passed"),
    (row("t", reward=0.0, exit_status="Submitted"), "submitted_failed"),
    (row("t", reward=0.0, exit_status="LimitsExceeded"), "limits_exceeded"),
    (row("t", reward=0.0, exit_status="TimeExceeded"), "time_exceeded"),
    (row("t", reward=0.0, model_failure="AgentTimeoutError", exit_status=None), "time_exceeded"),
    (row("t", reward=0.0, model_failure="RepeatedFormatError"), "repeated_format_error"),
    (row("t", exit_status="Submitted"), "unscored"),
    (row("t", status="error", reward=1.0), "infrastructure_error"),
])
def test_outcomes_are_classified_from_status_before_exit_status(item, expected):
    assert analysis().outcome(item) == expected


def test_continuous_mean_needs_both_verifier_metrics():
    module = analysis()
    assert module.value(row("t", modification_accuracy=0.2, regression_accuracy=0.6), "continuous_mean") == 0.4
    assert module.value(row("t", modification_accuracy=0.2), "continuous_mean") is None
    assert module.value(row("t"), "reward") is None


def test_lesson_traces_match_whole_tokens_in_tool_calls():
    module = analysis()
    lessons = [{"condition": "When sorting dates", "action": "Coerce with pd.to_datetime(errors='coerce') first."}]
    patterns = module.lesson_patterns(lessons)
    assert "pd.to_datetime" in patterns and "coerce" in patterns and "sorting" not in patterns
    def traced(command):
        return {"status": "completed", "commands": [command]}
    rows = [traced('{"command": "df[x] = pd.to_datetime(df[x], errors=\'coerce\')"}'),
            traced('{"command": "print(1)"}'), traced('{"command": "pd.to_datetimeX(1)"}'), {"status": "error"}]
    # Only whole tokens count: a longer identifier is not a trace of the lesson's API call.
    assert module.trace_rate(rows, lessons) == {"rate": 0.333, "tasks": 3, "patterns": len(patterns)}
    assert module.trace_rate([{"status": "completed", "commands": ["{}"]}], [])["rate"] is None


def test_verifier_details_reads_the_single_result_file(tmp_path):
    module = analysis()
    task = tmp_path / "tasks" / "t"
    trial = task / "jobs" / "job" / "t__x" / "verifier"
    trial.mkdir(parents=True)
    assert module.verifier_details(task) == {}
    (trial / "result.json").write_text('{"error_message": "output file not exist", "missing_output": true,'
                                       ' "invalid_output": false, "comparison": "value", "reward": 0}')
    assert module.verifier_details(task) == {"error_message": "output file not exist", "missing_output": True,
                                             "invalid_output": False, "comparison": "value"}
    extra = task / "jobs" / "other" / "t__y" / "verifier"
    extra.mkdir(parents=True)
    (extra / "result.json").write_text("{}")
    assert module.verifier_details(task) == {}  # ambiguous trials do not guess


def test_task_row_reads_any_harness_native_trajectory(tmp_path):
    module = analysis()
    folder = tmp_path / "control"
    agent = folder / "tasks/t/jobs/job/t__x/agent"
    agent.mkdir(parents=True)
    native = {"messages": [], "info": {"exit_status": "Submitted", "submission": ""}}
    (agent / "codebuddy.trajectory.json").write_text(__import__("json").dumps(native))
    atif = {"steps": [{"step_id": 1, "source": "agent",
                       "tool_calls": [{"tool_call_id": "c1", "function_name": "view_xlsx",
                                       "arguments": {"file_path": "/mnt/x.xlsx"}}]}]}
    (agent / "trajectory.json").write_text(__import__("json").dumps(atif))
    item = module.task_row(folder, row("t", reward=0.0))
    assert item["exit_status"] == "Submitted" and item["submitted"] is True
    assert item["commands"] == ['{"file_path": "/mnt/x.xlsx"}']
    assert item["tool_errors"] == {}


def test_failure_modes_bucket_completed_failures():
    module = analysis()
    rows = [row("passed-1-1", reward=1.0),
            dict(row("a-1-1", reward=0.0), missing_output=True),
            dict(row("b-1-1", reward=0.0), invalid_output=True),
            dict(row("c-1-1", reward=0.0), error_message="Regression error at X!D14"),
            row("d-1-1", reward=0.0)]
    assert module.failure_modes(rows) == {"missing_output": 1, "invalid_output": 1, "value_mismatch": 1,
                                          "no_verifier_detail": 1}


def test_has_output_requires_presence_and_metrics():
    module = analysis()
    full = dict(row("t", modification_accuracy=0.1, regression_accuracy=0.9), missing_output=False)
    assert module.has_output(full)
    assert not module.has_output({**full, "missing_output": True})
    assert not module.has_output({**full, "missing_output": None})
    assert not module.has_output(dict(row("t", modification_accuracy=0.1), missing_output=False))


def test_conditional_effects_condition_on_both_outputs_and_count_production():
    module = analysis()
    def task(name, mod, regr, output=True):
        return dict(row(name, modification_accuracy=mod, regression_accuracy=regr), missing_output=not output)
    batch = {"streams": {
        "control": [task("both-1-1", 0.2, 0.9), task("rsi-only-1-1", mod=0.0, regr=0.0, output=False),
                    task("ctrl-only-1-1", 0.4, 1.0)],
        "rsi": [task("both-1-1", 0.4, 1.0), task("rsi-only-1-1", 0.3, 0.8),
                task("ctrl-only-1-1", mod=0.0, regr=0.0, output=False)]}}
    effect = module.conditional_effects([batch])
    assert effect["production"] == {"both": 1, "rsi_only": 1, "control_only": 1, "neither": 0}
    assert effect["production_test"] == {"rsi_only": 1, "control_only": 1, "p": 1.0}
    assert effect["modification_accuracy"]["n"] == 1  # only the both-output pair
    assert effect["modification_accuracy"]["delta"] == pytest.approx(0.2)
    assert effect["regression_accuracy"]["delta"] == pytest.approx(0.1)


def test_delivery_stats_reports_paired_rate_difference_and_discordance():
    module = analysis()
    stats = module.delivery_stats([("a-1-1", True, True), ("b-1-1", False, True), ("c-1-1", True, False)])
    assert stats["n"] == 3
    assert stats["control_rate"] == stats["rsi_rate"] == 0.6667
    assert stats["delta"] == pytest.approx(0.0) and stats["rsi_only"] == 1 and stats["control_only"] == 1
    assert stats["p"] == 1.0
    one_sided = module.delivery_stats([("a-1-1", False, True), ("b-1-1", False, True)])
    assert one_sided["delta"] == pytest.approx(1.0) and one_sided["rsi_only"] == 2 and one_sided["p"] == 0.5


def test_delivery_breakdown_splits_by_category_and_applied_evolutions():
    module = analysis()
    def task(name, mod, regr, output=True):
        return dict(row(name, modification_accuracy=mod, regression_accuracy=regr), missing_output=not output)
    batch = {"index": 2, "streams": {
        "control": [task("a-1-1", 0.1, 0.9, output=False), task("b-1-1", 0.1, 0.9)],
        "rsi": [task("a-1-1", 0.2, 0.9), task("b-1-1", 0.1, 0.9, output=False)]}}
    result = module.delivery_breakdown([batch], {"a-1-1": "A", "b-1-1": "B"}, {2: 1})
    assert result["overall"]["n"] == 2 and result["overall"]["rsi_only"] == 1 and result["overall"]["control_only"] == 1
    assert result["by_category"]["A"]["delta"] == pytest.approx(1.0)
    assert result["by_category"]["B"]["delta"] == pytest.approx(-1.0)
    assert result["by_dose"]["1-5"]["n"] == 2
