"""scripts/analyze_tool_errors.py: error classification, recovery counting and rate helpers."""
import importlib.util
import json

from agent_research.common.paths import ROOT


def tool_analysis():
    spec = importlib.util.spec_from_file_location("analyze_tool_errors", ROOT / "scripts/analyze_tool_errors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atif(steps):
    return {"schema_version": "ATIF-v1", "steps": steps}


def step(calls=(), results=()):
    return {"tool_calls": list(calls), "observation": {"results": list(results)}}


def call(call_id="c1"):
    return {"tool_call_id": call_id, "function_name": "bash", "arguments": {"command": "pwd"}}


def fmt_error():
    return {"source_call_id": None, "content": "Your last output did not use any tool calls!",
            "extra": {"interrupt_type": "FormatError", "role": "user"}}


def result(returncode, output="ok"):
    return {"source_call_id": "c1", "content": output,
            "extra": {"role": "tool", "returncode": returncode, "raw_output": output}}


def test_task_stats_counts_kinds_and_recovery(tmp_path):
    module = tool_analysis()
    path = tmp_path / "trajectory.json"
    # format error step (no tool call), a clean call, then a failing call with nothing after it
    path.write_text(json.dumps(atif([
        step(results=[fmt_error()]),
        step(calls=[call()], results=[result(0)]),
        step(calls=[call("c2")], results=[result(1, "Traceback (most recent call last):\nKeyError: 'x'")]),
    ])))
    stats = module.task_stats(path)
    assert stats["calls"] == 2
    assert (stats["call_format"], stats["execution"], stats["timeout"]) == (1, 1, 0)
    # the format error is followed by a valid tool call; the execution error has no later clean step
    assert stats["recovered_call_format"] == 1 and stats["recovered_execution"] == 0
    assert module.value(stats, "errors_total") == 2.0
    assert module.value(stats, "errors_per_100_calls") == 100.0
    assert module.value(stats, "call_format_recovery") == 1.0
    assert module.value(stats, "execution_recovery") == 0.0
    assert module.value(stats, "repeat_signature_rate") == 0.0  # two distinct signatures
    assert module.task_stats(tmp_path / "missing.json") is None


def test_execution_error_recovers_when_a_later_clean_call_follows(tmp_path):
    module = tool_analysis()
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(atif([
        step(calls=[call()], results=[result(1, "Traceback (most recent call last):\nValueError: x")]),
        step(calls=[call("c2")], results=[result(0)]),
    ])))
    stats = module.task_stats(path)
    assert stats["execution"] == 1 and stats["recovered_execution"] == 1
    assert module.value(stats, "execution_recovery") == 1.0


def test_sign_test_and_effect_ignore_ties():
    module = tool_analysis()
    assert module.sign_test(0, 0) == 1.0
    assert module.sign_test(1, 1) == 1.0
    assert module.sign_test(2, 0) == 0.5
    rows = [(1, "a-1-1", {"execution": 2, "call_format": 0, "timeout": 0, "calls": 10,
                          "signatures": {"x": 2}, "recovered_execution": 0, "recovered_call_format": 0, "unattached": 0},
             {"execution": 0, "call_format": 0, "timeout": 0, "calls": 10,
              "signatures": {}, "recovered_execution": 0, "recovered_call_format": 0, "unattached": 0})]
    effect = module.effect(rows, "errors_execution")
    assert effect["n"] == 1 and effect["delta"] == -2.0 and effect["wins"] == 0 and effect["losses"] == 1
