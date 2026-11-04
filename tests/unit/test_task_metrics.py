import json

from agent_research.common.task_metrics import aggregate_metrics, collect_task_metrics, native_metrics


def trace():
    return {"info": {"model_stats": {"api_calls": 3}, "baseline": {"summary_usage": [
        {"prompt_tokens": 20, "completion_tokens": 4}]}, "execution": {
        "tool_calls": 3, "tool_calls_by_name": {"bash": 2, "submit": 1}, "command_timeouts": 1,
        "agent_elapsed_seconds": 5.0, "tool_elapsed_seconds": 2.0}}, "messages": [
        {"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 10,
            "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 6}}}}},
        {"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 12,
            "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 8}}}}}]}


def test_usage_summary_calls_cache_rounds_and_executed_tools():
    metrics = native_metrics(trace())
    assert (metrics["input_tokens"], metrics["output_tokens"], metrics["total_tokens"]) == (42, 9, 51)
    assert metrics["cache_tokens"] == 14  # Input includes cached tokens; do not add twice.
    assert metrics["rounds"] == 2 and metrics["model_calls"] == 3 and metrics["tool_calls"] == 3
    assert metrics["token_usage_complete"]
    assert not metrics["cache_usage_complete"]


def test_missing_usage_is_unknown_while_explicit_zero_is_measured():
    missing = native_metrics({"info": {}, "messages": [{"role": "assistant"}]})
    assert missing["input_tokens"] is None and missing["tool_calls"] is None
    assert not missing["token_usage_complete"]
    zero = native_metrics({"info": {}, "messages": [{"role": "assistant", "extra": {
        "response": {"usage": {"prompt_tokens": 0, "completion_tokens": 0}}}}]})
    assert zero["input_tokens"] == zero["total_tokens"] == 0
    totals = aggregate_metrics([missing, zero])
    assert totals["input_tokens"] == 0 and totals["coverage"]["input_tokens"] == 1
    assert not totals["token_usage_complete"]


def test_all_attempts_and_failure_trace_retained(tmp_path):
    for index in range(2):
        trial = tmp_path / "jobs/job" / f"task__{index}"
        (trial / "agent").mkdir(parents=True)
        (trial / "agent/mini-swe-agent.trajectory.json").write_text(json.dumps(trace()))
        if index == 0:
            (trial / "result.json").write_text(json.dumps({"started_at": "2026-11-02T00:00:00+00:00",
                "finished_at": "2026-11-02T00:00:10+00:00", "exception_info": {"exception_type": "test"}}))
    metrics = collect_task_metrics(tmp_path)
    assert len(metrics["attempts"]) == 2 and metrics["tool_calls"] == 6
    assert metrics["input_tokens"] == 84 and metrics["elapsed_seconds"] == 10
    assert metrics["coverage"]["elapsed_seconds"] == 1
    assert collect_task_metrics(tmp_path, elapsed_seconds=15)["elapsed_seconds"] == 15


def test_atif_and_result_fallback_without_model_specific_fields(tmp_path):
    trial = tmp_path / "jobs/job/case__x"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent/trajectory.json").write_text(json.dumps({"steps": [
        {"source": "user"}, {"source": "agent", "llm_call_count": 2}],
        "final_metrics": {"total_prompt_tokens": 9, "total_completion_tokens": 5}}))
    metrics = collect_task_metrics(tmp_path)
    assert metrics["input_tokens"] == 9 and metrics["rounds"] == 1 and metrics["model_calls"] == 2
    assert metrics["tool_calls"] is None
    assert metrics["attempts"][0]["metrics"]["source"] == "atif"


def test_corrupt_native_does_not_hide_error_or_abort_collection(tmp_path):
    trial = tmp_path / "jobs/job/case__x"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent/mini-swe-agent.trajectory.json").write_text('{"messages":[null]}')
    metrics = collect_task_metrics(tmp_path)
    assert metrics["input_tokens"] is None
    assert metrics["attempts"][0]["metrics"]["issues"]
