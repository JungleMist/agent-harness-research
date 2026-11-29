"""The standalone rsi package: inputs, LLM validation, L1/L2 methods and structured state.

No agent_research imports: everything is driven through the public protocols with fakes.
"""
import asyncio
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

import rsi
from rsi import (AgentState, CoachFailure, Completion, L1, L1Settings, L2, L2Settings, LLMConfig, LLMFailure,
                 TrajectoryRecord, build_evidence, load_l1_result)
from rsi.schema import compile_candidate

SRC = Path(rsi.__file__).parent
OBSERVER = {"max_excerpts": 4, "max_lessons": 2, "max_excerpt_chars": 200, "context_tokens": 8000,
            "wall_seconds": 60, "thinking": False}
COACH = {"steps": 3, "wall_seconds": 30, "command_timeout": 5, "thinking": True, "temperature": 0.7}
LLM = LLMConfig(model="openai/model", base_url="http://localhost:8000/v1", api_key="secret")


class FakeClient:
    """Answer by response schema; ``reply(kind, data, call)`` may override the canned answer."""

    def __init__(self, log, reply=None, tokens=10, seq=0):
        self.log, self.reply, self.tokens, self.seq = log, reply, tokens, seq

    def complete(self, messages, *, max_tokens, response_format, thinking=None, thinking_token_budget=None):
        schema = response_format["json_schema"]["schema"]["properties"]
        kind = ("observation" if "observation" in schema else "synthesis" if "lessons" in schema else "selection")
        data = json.loads(messages[1]["content"])
        call = {"kind": kind, "system": messages[0]["content"], "data": data, "max_tokens": max_tokens,
                "thinking": thinking, "budget": thinking_token_budget, "client": self.seq}
        self.log.append(call)
        value = self.reply(kind, data, call) if self.reply else None
        if value is None:
            if kind == "observation":
                value = {"observation": "Rows are one-based."}
            elif kind == "synthesis":
                value = {"lessons": [{"condition": "indexing rows", "action": "Use one-based rows.",
                                      "category": None, "evidence_ids": [data["observations"][0]["id"]]}]}
            else:
                value = {"candidate_id": schema["candidate_id"]["enum"][0], "reason": "best supported"}
                if "evidence_ids" in schema:
                    value["evidence_ids"] = schema["evidence_ids"]["items"]["enum"][:1]
        if isinstance(value, Completion):
            return value
        if isinstance(value, Exception):
            raise value
        return Completion(value if isinstance(value, str) else json.dumps(value), "stop",
                          {"total_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 1}})

    def count_tokens(self, messages):
        return self.tokens

    def describe(self):
        return {"fake": True}


def factory(log, reply=None, **kwargs):
    samplings = []

    def connect(llm, sampling, seconds):
        samplings.append(sampling)
        return FakeClient(log, reply, seq=len(samplings), **kwargs)
    connect.samplings = samplings
    return connect


def atif_file(path, steps, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "ATIF-v1.6", "steps": steps, "extra": extra}))
    return path


def tool_step(step_id, calls, results):
    return {"step_id": step_id, "source": "agent", "message": "",
            "tool_calls": [{"tool_call_id": cid, "function_name": "bash", "arguments": {"command": cmd}}
                           for cid, cmd in calls],
            "observation": {"results": results}}


def enriched_atif(path):
    """Shape produced by agent_research.common.atif.enrich_observations."""
    return atif_file(path, [
        {"step_id": 1, "source": "system", "message": "system"},
        {"step_id": 2, "source": "user", "message": "Mention Error: in the task prompt."},
        tool_step(3, [("bad", "python inspect.py"), ("ok", "pwd")], [
            {"source_call_id": "bad", "content": "IndexError: invalid coordinate",
             "extra": {"role": "tool", "native_message_index": 3, "returncode": 1, "raw_output": "IndexError: invalid coordinate\nfull output"}},
            {"source_call_id": "ok", "content": "/workspace", "extra": {"role": "tool", "native_message_index": 4, "returncode": 0}}]),
        tool_step(4, [("bad", "python inspect.py")], [
            {"content": "Invalid call arguments", "extra": {"role": "user", "native_message_index": 6, "interrupt_type": "FormatError"}},
            {"content": "Error: please submit", "extra": {"role": "user", "native_message_index": 7}}]),
        tool_step(5, [("bad", "python inspect.py")], [
            {"source_call_id": "bad", "content": "", "extra": {"role": "tool", "native_message_index": 9, "returncode": 2}}]),
    ], extra={"unattached_observations": [
        {"content": "Your last output did not use any tool calls!",
         "extra": {"role": "user", "interrupt_type": "FormatError", "native_message_index": 2}}]})


def records(tmp_path, **overrides):
    passed = TrajectoryRecord(id="r1:a:1", task="a", outcome="passed", category="Debugging", reward=1,
                              atif=enriched_atif(tmp_path / "a.json"))
    unscored = TrajectoryRecord(id="r1:b:1", task="b", outcome="unscored", category="Debugging",
                                atif=atif_file(tmp_path / "b.json", [tool_step(42, [("call", "view")], [
                                    {"source_call_id": "call", "content": '{"error": "Missing file"}'}])]))
    return [passed, unscored]


# --- Module boundary --------------------------------------------------------------------------

def test_rsi_is_standalone_and_its_schema_has_no_package_imports():
    for path in SRC.glob("*.py"):
        imports = "\n".join(line for line in path.read_text().splitlines() if re.match(r"\s*(from|import) ", line))
        for forbidden in ("agent_research", "minisweagent", "harbor", "litellm"):
            assert forbidden not in imports, (path, forbidden)
    schema_imports = [line for line in (SRC / "schema.py").read_text().splitlines() if re.match(r"(from|import) ", line)]
    assert all(line.split()[1] in {"json", "pathlib", "re", "sys"} for line in schema_imports)


# --- Configuration validated at initialization ------------------------------------------------

def test_llm_config_validates_and_hides_the_key():
    assert "secret" not in repr(LLM) and "secret" not in json.dumps(LLM.identity())
    for bad in ({"model": ""}, {"model": "m", "temperature": 3}, {"model": "m", "top_p": True},
                {"model": "m", "max_input_tokens": 0}, {"model": "m", "base_url": ""}):
        with pytest.raises(ValueError):
            LLMConfig(**bad)


def test_observer_settings_validation_and_budget_caps():
    assert L1Settings.from_mapping({**OBSERVER, "output_tokens": 300}).observation_output_tokens == 300
    for bad in ({"output_tokens": 1, "observation_output_tokens": 1}, {"thinking": "yes"}, {"unknown": 1},
                {"self_consistency": {"n": 3}},  # requires thinking
                {"synthesis_output_tokens": 8000}, {"output_retries": -1}, {"temperature": 5}):
        with pytest.raises(ValueError):
            L1Settings.from_mapping({**OBSERVER, **bad})
    settings = L1Settings.from_mapping({**OBSERVER, "thinking": True, "self_consistency": {}})
    assert settings.self_consistency == {"n": 3, "candidate_wall_seconds": 15}
    assert settings.temperature == 0.7 and settings.length_fallback is True
    assert (settings.observation_output_tokens, settings.synthesis_output_tokens) == (2560, 4096)
    assert L1Settings.from_mapping(settings.to_dict()) == settings
    with pytest.raises(ValueError, match="no input budget"):
        L1(LLMConfig(model="m", max_input_tokens=1000), OBSERVER, factory([]))


def test_coach_settings_validation():
    assert L2Settings.from_mapping(COACH).best_of_n == 3
    budget = L2Settings.from_mapping({**COACH, "reasoning_budget": {"mode": "total_only"}})
    assert budget.output_retries == 2 and budget.reasoning_budget["answer_tokens"] == 2048
    for bad in ({"steps": 0}, {"thinking": None}, {"best_of_n": 0}, {"output_retries": -1}, {"extra": 1},
                {"temperature": 3}):
        with pytest.raises(ValueError):
            L2Settings.from_mapping({**COACH, **bad})


def test_native_reasoning_budget_is_probed_once_at_initialization(monkeypatch):
    import httpx
    seen = []

    def get(url, **kwargs):
        seen.append(url)
        request = httpx.Request("GET", url)
        return httpx.Response(200, request=request, json={"components": {"schemas": {"Req": {"properties": {}}}},
                              "paths": {"/v1/chat/completions": {"post": {"requestBody": {"content": {
                                  "application/json": {"schema": {"$ref": "#/components/schemas/Req"}}}}}}}})

    monkeypatch.setattr(httpx, "get", get)
    native = {**OBSERVER, "thinking": True, "reasoning_budget": {}}
    with pytest.raises(ValueError, match="does not advertise"):
        L1(LLM, native, factory([]))
    assert seen == ["http://localhost:8000/openapi.json"]
    L1(LLM, native, factory([]), probe=False)
    L1(LLM, {**native, "reasoning_budget": {"mode": "total_only"}}, factory([]))
    with pytest.raises(ValueError, match="explicit vLLM base_url"):
        L2(LLMConfig(model="m"), {**COACH, "reasoning_budget": {}}, None, factory([]))
    assert len(seen) == 1


# --- Input and evidence -----------------------------------------------------------------------

def test_trajectory_record_validation_and_roundtrip(tmp_path):
    record = TrajectoryRecord(id="x", task="t", outcome="failed", reward=0, atif=str(tmp_path / "a.json"),
                              metadata={"source": "s"})
    assert TrajectoryRecord.from_dict(json.loads(json.dumps(record.to_dict()))) == record
    for bad in ({"outcome": "error"}, {"id": ""}, {"reward": True}, {"metadata": {"outcome": "x"}}):
        with pytest.raises(ValueError):
            TrajectoryRecord(**{"id": "x", "task": "t", "outcome": "failed", **bad})
    with pytest.raises(ValueError, match="unique"):
        build_evidence([record, record], max_excerpts=2, max_excerpt_chars=10)


def test_evidence_from_atif_tool_metadata_excerpts_and_budget(tmp_path):
    evidence = build_evidence(records(tmp_path), max_excerpts=2, max_excerpt_chars=60)
    first_turn, execution, malformed, silent, atif = evidence.tool_errors
    assert first_turn["kind"] == "call_format" and first_turn["step_index"] is None and first_turn["calls"] == []
    assert execution["returncode"] == 1 and execution["observation"].endswith("full output")
    assert [call["id"] for call in execution["calls"]] == ["bad"] and execution["outcome"] == "passed"
    assert malformed["kind"] == "call_format" and malformed["step_id"] == 4
    assert silent["returncode"] == 2 and silent["tool_call_id"] == "bad"
    assert atif["outcome"] == "unscored" and atif["diagnostic"] == "Missing file" and atif["step_id"] == 42
    assert [e["id"] for e in evidence.tool_errors] == [
        "r1:a:1:tool-error:1", "r1:a:1:tool-error:2", "r1:a:1:tool-error:3", "r1:a:1:tool-error:4",
        "r1:b:1:tool-error:1"]
    # One of two slots is reserved for a distinct tool error; only scored attempts give excerpts.
    assert [e["id"] for e in evidence.selected_tool_errors] == ["r1:a:1:tool-error:1"]
    assert [e["id"] for e in evidence.selected] == ["r1:a:1"]
    assert all(len(item["text"]) <= 60 for item in evidence.selected[0]["excerpt"])
    assert evidence.categories == {"r1:a:1:tool-error:1": "Debugging", "r1:a:1": "Debugging"}


# --- L1 ---------------------------------------------------------------------------------------

def test_l1_observes_each_item_and_synthesizes_cited_lessons(tmp_path):
    log = []
    connect = factory(log)
    result = L1(LLM, OBSERVER, connect).learn(records(tmp_path), tmp_path / "l1", metadata={"round": 1})
    assert result.status == "updated" and result.pack.metadata == {"round": 1}
    assert [call["kind"] for call in log] == ["observation"] * 4 + ["synthesis"]
    assert "tool call mistake" in log[0]["system"] and "Cite the corresponding tool-error ID" in log[-1]["system"]
    # observer thinking=false is explicit; LLM sampling applies.
    assert {call["thinking"] for call in log} == {False} and connect.samplings[0].temperature == 0
    assert result.pack.lessons[0].evidence_ids == ("r1:a:1:tool-error:1",)
    assert load_l1_result(tmp_path / "l1") == result
    calls = json.loads((tmp_path / "l1/observations.json").read_text())["calls"]
    assert all(call["status"] == "validated" for call in calls)

    log.clear()
    L1(LLM, {**OBSERVER, "thinking": True}, factory(log)).learn(records(tmp_path), tmp_path / "thinking")
    assert {call["thinking"] for call in log} == {None}  # endpoint default


def test_l1_format_retries_resume_and_failure_types(tmp_path):
    log = []
    invalid = iter(['{"lessons": "no"}', "not json"])

    def reply(kind, data, call):
        return next(invalid, None) if kind == "synthesis" else None

    result = L1(LLM, OBSERVER, factory(log, reply)).learn(records(tmp_path), tmp_path / "l1")
    attempts = [c for c in json.loads((tmp_path / "l1/observations.json").read_text())["calls"]
                if c["stage"] == "synthesis"]
    assert [c["status"] for c in attempts] == ["invalid_output", "invalid_output", "validated"]
    assert "Previous response was invalid" in log[-1]["system"]

    def unused(kind, data, call):
        raise AssertionError("validated calls must be reused")
    resumed = L1(LLM, OBSERVER, factory([], unused)).learn([], tmp_path / "l1", resume=True)
    assert resumed.pack == result.pack
    assert json.loads((tmp_path / "l1/observations.json").read_text())["reused_calls"] == 5

    with pytest.raises(LLMFailure, match="failed validation"):
        L1(LLM, {**OBSERVER, "output_retries": 0}, factory([], lambda *a: "{}")).learn(records(tmp_path), tmp_path / "x")
    with pytest.raises(LLMFailure, match="context budget"):
        L1(LLM, OBSERVER, factory([], tokens=7000)).learn(records(tmp_path), tmp_path / "y")
    with pytest.raises(LLMFailure, match="transport failed: TimeoutError"):
        L1(LLM, OBSERVER, factory([], lambda *a: TimeoutError())).learn(records(tmp_path), tmp_path / "z")
    statuses = {json.loads((tmp_path / d / "observations.json").read_text())["calls"][-1]["status"]
                for d in "yz"}
    assert statuses == {"budget_exceeded", "transport_failed"}


def test_l1_without_evidence(tmp_path):
    timeout = TrajectoryRecord(id="r2:a:1", task="a", outcome="failed", reward=0, model_failure="AgentTimeoutError")
    prior = L1(LLM, OBSERVER, factory([])).learn(records(tmp_path), tmp_path / "r1").pack
    result = L1(LLM, OBSERVER, factory([])).learn([timeout], tmp_path / "r2", prior=prior)
    assert result.status == "skipped_no_evidence" and result.pack.lessons == prior.lessons
    with pytest.raises(ValueError, match="No scored excerpts"):
        L1(LLM, OBSERVER, factory([])).learn([TrajectoryRecord(id="i", task="a", outcome="unscored")], tmp_path / "r3")


def test_l1_self_consistency_groups_independent_samples_and_judges(tmp_path):
    log = []

    def reply(kind, data, call):
        if kind == "synthesis":
            ref = data["observations"][0]["id"]
            # Independent sessions 1 and 3 agree; session 2 differs.
            action = "Use one-based rows." if call["client"] != 2 else "Check headers first."
            return {"lessons": [{"condition": "indexing rows", "action": action, "category": None,
                                 "evidence_ids": [ref]}]}
        if kind == "selection":
            return {"candidate_id": "option_1", "evidence_ids": [next(iter(data["evidence"]))["id"]],
                    "reason": "direct support"}
    settings = {**OBSERVER, "thinking": True, "self_consistency": {"n": 3}, "context_tokens": 8000}
    connect = factory(log, reply)
    result = L1(LLM, settings, connect, probe=False).learn(records(tmp_path), tmp_path / "l1")
    decision = json.loads((tmp_path / "l1/l1_decision.json").read_text())
    assert decision["status"] == "selected" and sorted(map(sorted, decision["groups"].values())) == [["001", "003"], ["002"]]
    judge = [c for c in log if c["kind"] == "selection"]
    assert len(judge) == 1 and judge[0]["thinking"] is False and connect.samplings[-1].temperature == 0
    assert connect.samplings[0].temperature == 0.7
    assert decision["structured_calls"] == len(log)
    winner = decision["aliases"]["option_1"][0]
    assert result.observations == json.loads((tmp_path / f"l1/l1_candidates/{winner}/observations.json").read_text())["calls"]


# --- L2 ---------------------------------------------------------------------------------------

class FakeRunner:
    def __init__(self, candidates, completed=()):
        self.candidates, self.done, self.jobs = candidates, set(completed), []

    def completed(self, workdir):
        return workdir.name in self.done

    async def run(self, job):
        self.jobs.append(job)
        value = self.candidates(job)
        if isinstance(value, Exception):
            raise value
        path = job.workdir / "candidate.json"
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def metrics(self, workdir):
        return {"format_reminders": ["fix"] if (workdir / "candidate.json").exists() else []}


def l1_result(tmp_path):
    return L1(LLM, OBSERVER, factory([])).learn(records(tmp_path), tmp_path / "l1")


def block(text, ref="r1:a:1"):
    return {"blocks": {"inspection_guidance": {"text": text, "evidence_ids": [ref]}}}


def test_l2_best_of_n_validates_selects_and_resumes(tmp_path):
    l1 = l1_result(tmp_path)
    runner = FakeRunner(lambda job: block(f"Check sheet {job.index}."))
    log = []
    l2 = L2(LLM, {**COACH, "reasoning_budget": {"mode": "total_only"}}, runner, factory(log))
    assert l2.candidate_count == 3
    assert l2.coach_request() == {"enable_thinking": True, "temperature": 0.7, "max_output_tokens": 4096}
    result = asyncio.run(l2.evolve(l1, tmp_path / "l2", metadata={"round": 1}))
    assert result.decision["status"] == "accepted" and len(runner.jobs) == 3
    assert [c["kind"] for c in log] == ["selection"] and log[0]["thinking"] is False
    assert result.state.blocks["inspection_guidance"].text.startswith("Check sheet")
    assert result.state.lessons == l1.pack.lessons and result.state.metadata == {"round": 1}
    assert AgentState.load(result.path) == result.state
    job = runner.jobs[0]
    assert job.output_retries == 2 and job.llm is LLM and job.verifier.name == "schema.py"
    assert "/sandbox/evidence.json" in job.instruction(evidence="/sandbox/evidence.json", candidate="/out/c.json")
    again = asyncio.run(l2.evolve(l1, tmp_path / "l2", metadata={"round": 1}))
    assert len(runner.jobs) == 3 and again.state == result.state
    with pytest.raises(ValueError, match="different inputs"):
        asyncio.run(L2(LLM, {**COACH, "steps": 9}, runner, factory([])).evolve(l1, tmp_path / "l2"))


@pytest.mark.parametrize("candidate, status", [
    (CoachFailure("launcher failed; see coach_launcher.log"), "coach_failed_l1_only"),
    (ValueError("Coach verifier did not accept the candidate"), "rejected"),
    ({"blocks": {"unknown": {"text": "x", "evidence_ids": ["r1:a:1"]}}}, "rejected"),
    ({"lessons": [{"condition": "x", "action": "y", "category": None, "evidence_ids": ["missing"]}]}, "rejected"),
    ("x" * 20_000, "rejected"),
])
def test_l2_failures_keep_l1_lessons_and_parent_blocks(tmp_path, candidate, status):
    l1 = l1_result(tmp_path)
    parent = AgentState.from_dict({**compile_candidate(block("prior"), l1.pack.to_dict(), {}), "metadata": {}})
    result = asyncio.run(L2(LLM, {**COACH, "thinking": False}, FakeRunner(lambda job: candidate), factory([]))
                         .evolve(l1, tmp_path / "l2", parent=parent))
    assert result.decision["status"] == status and len(result.decision["candidates"]) == 1
    assert result.state.lessons == l1.pack.lessons and result.state.blocks["inspection_guidance"].text == "prior"


def test_l2_duplicates_single_valid_and_judge_failure(tmp_path):
    l1 = l1_result(tmp_path)
    same = asyncio.run(L2(LLM, COACH, FakeRunner(lambda job: block("Same.")), factory([]))
                       .evolve(l1, tmp_path / "same"))
    assert same.decision["status"] == "accepted" and "judge" not in same.decision
    empty = asyncio.run(L2(LLM, COACH, FakeRunner(lambda job: {}), factory([])).evolve(l1, tmp_path / "empty"))
    assert empty.decision["status"] == "no_update"
    failing = asyncio.run(L2(LLM, COACH, FakeRunner(lambda job: block(f"Text {job.index}.")),
                             factory([], lambda *a: "invalid")).evolve(l1, tmp_path / "judge"))
    assert failing.decision["status"] == "judge_failed_l1_only" and failing.state.blocks == {}
    assert len(failing.decision["judge"]["calls"]) == 2  # output_retries defaults to one reminder


def test_l2_reuses_completed_attempt_and_charges_spent_reminders(tmp_path):
    l1 = l1_result(tmp_path)
    root = tmp_path / "l2/candidates/001"
    (root / "attempt_001").mkdir(parents=True)
    (root / "attempt_001/candidate.json").write_text(json.dumps(block("Recovered.")))
    (root / "attempt_002").mkdir()
    runner = FakeRunner(lambda job: block("Fresh."))
    settings = {**COACH, "thinking": False, "output_retries": 3}
    asyncio.run(L2(LLM, settings, runner, factory([])).evolve(l1, tmp_path / "l2"))
    assert runner.jobs[0].workdir.name == "attempt_003" and runner.jobs[0].output_retries == 2

    root = tmp_path / "again/candidates/001"
    (root / "attempt_001").mkdir(parents=True)
    runner = FakeRunner(lambda job: block("Collected."), completed={"attempt_001"})
    result = asyncio.run(L2(LLM, settings, runner, factory([])).evolve(l1, tmp_path / "again"))
    assert runner.jobs[0].workdir.name == "attempt_001"
    assert result.decision["candidates"][0]["reused_completed_attempt"] is True


def test_l2_candidate_count_requires_stochastic_sampling():
    assert L2(LLM, {**COACH, "thinking": False}, None, factory([])).candidate_count == 1
    assert L2(LLM, {**COACH, "temperature": 0}, None, factory([])).candidate_count == 1
    inherited = L2(LLMConfig(model="m", temperature=0.4), {**COACH, "temperature": None, "best_of_n": 5}, None,
                   factory([]))
    assert inherited.candidate_count == 5 and inherited.coach_request()["temperature"] == 0.4


def test_l2_skips_without_l1_evidence(tmp_path):
    l1 = L1(LLM, OBSERVER, factory([])).learn(
        [TrajectoryRecord(id="a", task="a", outcome="failed", model_failure="RepeatedFormatError")], tmp_path / "l1")
    runner = FakeRunner(lambda job: pytest.fail("no coach without evidence"))
    result = asyncio.run(L2(LLM, COACH, runner, factory([])).evolve(l1, tmp_path / "l2"))
    assert result.decision["status"] == "skipped_no_evidence" and result.state.lessons == ()


@pytest.mark.parametrize("candidate, reward", [
    (block("Inspect the sheet."), "1"),
    ({"blocks": {"inspection_guidance": {"rules": {"a": "b"}}}}, "0"),
    ({"lessons": [{"condition": "x", "action": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "category": None,
                   "evidence_ids": ["r1:a:1"]}]}, "0"),
])
def test_standalone_verifier_matches_host_validation(tmp_path, candidate, reward):
    pack = {"lessons": [], "max_lessons": 2, "evidence_categories": {"r1:a:1": "Debugging"}}
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"current_blocks": {}, "evidence_categories": {}, "l1_pack": pack}))
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    subprocess.run([sys.executable, "-I", str(SRC / "schema.py"), str(path), str(evidence), str(tmp_path / "r")],
                   check=True, cwd=tmp_path)
    assert (tmp_path / "r").read_text().strip() == reward
    if reward == "1":
        assert compile_candidate(candidate, pack, {})["blocks"]["inspection_guidance"]["text"] == "Inspect the sheet."


def test_compile_replaces_lessons_and_removes_blocks():
    pack = {"lessons": [], "max_lessons": 2, "evidence_categories": {"r2:t:1": "Debugging"}}
    parent = {"blocks": {"verification_guidance": {"text": "old", "evidence_ids": ["r1:t:1"]}},
              "evidence_categories": {"r1:t:1": "Debugging"}}
    lesson = {"condition": "debugging", "action": "Inspect.", "category": "Debugging", "evidence_ids": ["r1:t:1"]}
    state = compile_candidate({"lessons": [lesson], "blocks": {"verification_guidance": None}}, pack, parent)
    assert state["blocks"] == {} and state["lessons"] == [lesson]
    assert state["evidence_categories"] == {"r1:t:1": "Debugging"} and parent["blocks"]


def test_agent_state_guidance_is_routed_structured_data():
    lessons = [{"condition": c, "action": "a", "category": cat, "evidence_ids": [ref]}
               for c, cat, ref in (("global", None, "g"), ("debug", "Debugging", "d"), ("other", "Other", "o"))]
    state = AgentState.from_dict({"schema_version": 2, "max_lessons": 6, "lessons": lessons, "metadata": {"round": 2},
                                  "blocks": {"verification_guidance": {"text": "Verify.", "evidence_ids": ["g"]},
                                             "inspection_guidance": {"text": "Inspect.", "evidence_ids": ["d"]}},
                                  "evidence_categories": {"g": None, "d": "Debugging", "o": "Other"}})
    guidance = state.guidance("Debugging")
    assert [(item.id, item.lesson.condition) for item in guidance.lessons] == [("L1-01", "global"), ("L1-02", "debug")]
    assert [b.slot for b in guidance.blocks] == ["inspection_guidance", "verification_guidance"]
    assert [item.id for item in state.guidance("Other").lessons] == ["L1-01", "L1-03"]
    assert AgentState.from_dict(state.to_dict()) == state
    with pytest.raises(ValueError, match="Incompatible"):
        AgentState.from_dict({**state.to_dict(), "schema_version": 1})
