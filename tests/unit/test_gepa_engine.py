import ast
import json
import sys
from pathlib import Path
from random import Random

import pytest

from gepa import (
    Candidate,
    EvalScore,
    GepaEngine,
    ParetoArchive,
    ReflectiveMutator,
    SystemAwareMerger,
    TaskRollout,
)
from gepa.types import SLOT_NAMES
from gepa.validation import validate


def test_stdlib_boundary():
    for p in Path("src/gepa").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                assert node.module.split(".")[0] in sys.stdlib_module_names
            if isinstance(node, ast.Import):
                assert all(n.name.split(".")[0] in sys.stdlib_module_names for n in node.names)


C0 = Candidate("c0", dict.fromkeys(SLOT_NAMES, "x"))


def test_validation():
    assert validate(dict(C0.slots, system_role="a" * 1200))[0]
    assert validate(dict(C0.slots, task_framing="a" * 3600))[0]
    for value in ("", "a" * 1201, "</state_reminder>"):
        assert not validate(dict(C0.slots, system_role=value))[0]
    assert not validate(dict(C0.slots, task_framing="a" * 3601))[0]
    assert not validate(dict(C0.slots, system_role="y"), parent=C0, target_slots=["task_framing"])[0]


def test_mutation_feedback_and_retry():
    row = TaskRollout(
        EvalScore("t", "completed", 0, 0, 0, exposed_slots=["format_recovery"]),
        instruction="private fixture detail",
    )
    prompts = []

    def client(prompt):
        prompts.append(prompt)
        return "bad" if len(prompts) == 1 else '{"format_recovery":"fixed"}'

    attempts = []
    child = ReflectiveMutator(client, feedback_mode="score_only").propose(C0, [row], 1, Random(2), attempts)
    assert len(attempts) == 2 and child.updated_slots == ("format_recovery",)
    assert "private fixture detail" not in prompts[0]
    assert ReflectiveMutator(client).propose(C0, [], 2, Random(0), []) is None


def test_frontier_merge_and_ties():
    archive = ParetoArchive()

    def add(c, x, y):
        archive.add(c, [EvalScore(k, "completed", 0, s, s) for k, s in (("x", x), ("y", y))])

    add(C0, 0, 0)
    a = Candidate("a", dict(C0.slots, system_role="A"), ("c0",), generation=1)
    b = Candidate("b", dict(C0.slots, task_framing="B"), ("c0",), generation=2)
    add(a, 1, 0)
    add(b, 0, 1)
    assert archive.frontier() == ["a", "b"] and archive.best() == a
    merged = SystemAwareMerger().propose(archive, 3, set())
    assert merged.slots["system_role"] == "A" and merged.slots["task_framing"] == "B"
    assert SystemAwareMerger().propose(archive, 4, {merged.sha256}) is None


def test_budget_cache_and_resume(tmp_path):
    class Evaluator:
        calls = []

        def evaluate(self, c, tasks, *, stage, seed):
            self.calls.extend((t, c.sha256) for t in tasks)
            return [
                TaskRollout(EvalScore(t, "completed", int(c != C0), 0, 0, exposed_slots=["system_role"]))
                for t in tasks
            ]

    ev = Evaluator()
    mutator = ReflectiveMutator(lambda prompt: json.dumps({"system_role": "rewritten"}))
    engine = GepaEngine(
        ev, mutator, tmp_path, seed=3, config_sha256="cfg", max_candidates=4, max_eval_calls=3
    )
    first = engine.run(C0, ["t"], ["v"])
    assert first != C0 and len(ev.calls) == len(set(ev.calls)) == 4
    assert engine.run(C0, ["t"], ["v"], resume=True).sha256 == first.sha256
    assert len(ev.calls) == 4
    assert {f.stem for f in (tmp_path / "checkpoints").iterdir()} == {"dose_0", "dose_half", "dose_full", "budget"}


def test_resume_reuses_a_proposal_after_interrupted_validation(tmp_path):
    class InterruptedEvaluator:
        failed = False

        def evaluate(self, c, tasks, *, stage, seed):
            if c.origin == "mutation" and stage == "validation" and not self.failed:
                self.failed = True
                raise OSError("interrupted")
            return [
                TaskRollout(
                    EvalScore(
                        t, "completed", float(c.origin == "mutation"), 0, 0, exposed_slots=("system_role",)
                    )
                )
                for t in tasks
            ]

    import pytest

    prompts = []

    def reflect(prompt):
        prompts.append(prompt)
        return '{"system_role":"edit"}'

    engine = GepaEngine(
        InterruptedEvaluator(),
        ReflectiveMutator(reflect),
        tmp_path,
        config_sha256="cfg",
        seed=42,
        max_candidates=1,
    )
    with pytest.raises(OSError, match="interrupted"):
        engine.run(C0, ["t"], ["v"])
    assert engine.run(C0, ["t"], ["v"], resume=True).origin == "mutation"
    assert len(prompts) == 1


def test_validation_ranking_uses_shared_scored_tasks():
    archive = ParetoArchive()
    child = Candidate("child", dict(C0.slots, system_role="new"))
    archive.add(C0, [EvalScore("x", "completed", 0, 0, 0), EvalScore("y", "completed", 1, 1, 1)])
    assert archive.add(child, [EvalScore("x", "completed", 0, 1, 0), EvalScore("y", "error", None)])
    assert archive.best() == child and archive.frontier() == ["child"]
    assert not archive.add(C0, [EvalScore("x", "error", None)])


def test_train_gate_and_reflection_exclude_infrastructure(tmp_path):
    class Evaluator:
        def evaluate(self, candidate, tasks, *, stage, seed):
            rows = []
            for task in tasks:
                failed = task == "infra" or task == "unpaired" and candidate == C0
                # A child-only success must not improve the paired gate.
                score = EvalScore(
                    task,
                    "error" if failed else "completed",
                    int(task == "unpaired"),
                    0,
                    0,
                    exposed_slots=["system_role"],
                )
                rows.append(TaskRollout(score, instruction=task))
            return rows

    def reflect(prompt):
        assert [r["instruction"] for r in json.loads(prompt)["feedback"]] == ["scored"]
        return '{"system_role":"rewritten"}'

    engine = GepaEngine(
        Evaluator(), ReflectiveMutator(reflect), tmp_path, seed=1, max_candidates=1, config_sha256="cfg"
    )
    assert engine.run(C0, ["scored", "infra", "unpaired"], ["validation"]) == C0
    event = json.loads((tmp_path / "search_state.json").read_text())["rounds"][0]
    assert (event["status"], event["scored_pairs"]) == ("gate_rejected", 1)


def test_budget_checkpoints_record_selection_before_crossing(tmp_path):
    class Evaluator:
        def evaluate(self, candidate, tasks, *, stage, seed):
            return [TaskRollout(EvalScore(t, "completed", int(candidate != C0), 0, 0,
                                         exposed_slots=["system_role"])) for t in tasks]

    engine = GepaEngine(
        Evaluator(), ReflectiveMutator(lambda prompt: '{"system_role":"rewritten"}'),
        tmp_path, seed=3, config_sha256="cfg", max_candidates=1, max_eval_calls=8,
        minibatch_size=1, budget_checkpoints=[0, 2, 3, 8],
    )
    selected = engine.run(C0, ["a", "b", "c", "d"], ["v"])
    checkpoints = tmp_path / "checkpoints" / "budget"
    assert {p.stem for p in checkpoints.iterdir()} == {"0", "2", "3", "end"}
    crossing = json.loads((checkpoints / "2.json").read_text())
    assert crossing["candidate"]["sha256"] == C0.sha256
    assert crossing["billed_task_evaluations"] == 0
    assert crossing["observed_at"] == 3
    exact = json.loads((checkpoints / "3.json").read_text())
    assert exact["candidate"]["sha256"] == selected.sha256 != C0.sha256
    assert exact["billed_task_evaluations"] == 3
    engine.run(C0, ["a", "b", "c", "d"], ["v"], resume=True)
    assert json.loads((checkpoints / "end.json").read_text())["reached"] == [0, 2, 3]


def test_resume_keeps_second_batch_and_budget(tmp_path):
    class Evaluator:
        fail_tasks = None

        def evaluate(self, c, tasks, *, stage, seed):
            if c != C0 and tasks == self.fail_tasks:
                self.fail_tasks = None
                raise OSError("interrupted during second batch")
            return [TaskRollout(EvalScore(t, "completed", 0, float(c != C0), 1,
                                         exposed_slots=["system_role"])) for t in tasks]

    def create(path, evaluator):
        return GepaEngine(
            evaluator, ReflectiveMutator(lambda prompt: '{"system_role":"rewritten"}'),
            path, seed=3, config_sha256="cfg", max_candidates=1, max_eval_calls=8,
            minibatch_size=1, gate_mode="second_batch", second_batch={"noise_band": {"continuous": 1}},
            budget_checkpoints=[2, 5],
        )

    train, val = list("abcdef"), ["v"]
    continuous = tmp_path / "continuous"
    create(continuous, Evaluator()).run(C0, train, val)
    expected = json.loads((continuous / "search_state.json").read_text())
    replay = tmp_path / "replay"
    evaluator = Evaluator()
    evaluator.fail_tasks = expected["rounds"][0]["gate"]["second_batch"]
    engine = create(replay, evaluator)
    with pytest.raises(OSError, match="interrupted during second batch"):
        engine.run(C0, train, val)
    engine.run(C0, train, val, resume=True)
    actual = json.loads((replay / "search_state.json").read_text())
    for field in ("second_batch", "decision"):
        assert actual["rounds"][0]["gate"][field] == expected["rounds"][0]["gate"][field]
    assert actual["rounds"][0]["billed_after"] == expected["rounds"][0]["billed_after"]
    assert actual["budget_checkpoints"] == expected["budget_checkpoints"]


def test_second_batch_accepts_after_low_coverage(tmp_path):
    class Evaluator:
        def __init__(self):
            self.seen = {}

        def evaluate(self, candidate, tasks, *, stage, seed):
            if stage == "validation":
                return [TaskRollout(EvalScore(t, "completed", int(candidate != C0), 0, 0,
                                             exposed_slots=["system_role"])) for t in tasks]
            if candidate == C0:
                return [TaskRollout(EvalScore(t, "completed", 0, 0, 0,
                                             exposed_slots=["system_role"]), instruction=t)
                        for t in tasks]
            self.seen[candidate.id] = self.seen.get(candidate.id, 0) + 1
            first = self.seen[candidate.id] == 1
            return [
                TaskRollout(
                    EvalScore(t, "error" if first else "completed",
                              None if first else 1, 0, 0,
                              exposed_slots=["system_role"]),
                    instruction=t,
                )
                for t in tasks
            ]

    engine = GepaEngine(
        Evaluator(), ReflectiveMutator(lambda prompt: '{"system_role":"rewritten"}'),
        tmp_path, seed=7, config_sha256="cfg", max_candidates=1, max_eval_calls=20,
        minibatch_size=2, gate_mode="second_batch",
        second_batch=dict(trigger_valid_fraction=0.5, required_coverage=0.5,
                          noise_band={"reward": 0.0}),
    )
    best = engine.run(C0, ["a", "b", "c", "d"], ["v"],
                      train_clusters={"a": "ca", "b": "cb", "c": "cc", "d": "cd"})
    assert best != C0
    event = json.loads((tmp_path / "search_state.json").read_text())["rounds"][0]
    assert event["status"] == "accepted"
    assert "coverage_low" in event["gate"]["trigger_reasons"]
    assert event["gate"]["second_batch"] and set(event["gate"]["second_batch"]).isdisjoint(event["gate"]["first_batch"])
    assert event["gate"]["combined_coverage"] >= 0.5


def test_atomic_preserving_gate_rejects_uncorrected_modification_gain(tmp_path):
    train = ["ie-04388", "ie-06229", "ie-01011", "ie-03411"]
    validation = [f"v{i}" for i in range(6)]

    class Evaluator:
        def evaluate(self, candidate, tasks, *, stage, seed):
            rows = []
            for task in tasks:
                if stage == "validation" or task != "ie-03411":
                    score = EvalScore(task, "completed", 1.0, 1.0, 1.0,
                                      target_style_preservation=1.0, exposed_slots=["system_role"])
                elif candidate == C0:
                    score = EvalScore(task, "completed", 0.0, 0.0, 1.0,
                                      target_style_preservation=0.0, exposed_slots=["system_role"])
                else:
                    score = EvalScore(task, "completed", 0.0, 1.0, 1.0,
                                      target_style_preservation=0.0, exposed_slots=["system_role"])
                rows.append(TaskRollout(score, instruction=task))
            return rows

    engine = GepaEngine(
        Evaluator(), ReflectiveMutator(lambda prompt: '{"system_role":"rewritten"}'),
        tmp_path, seed=43, config_sha256="new-gate-namespace", max_candidates=1,
        max_eval_calls=8, minibatch_size=4, gate_mode="atomic_preserving",
        min_paired_tasks=3, require_full_validation_panel=True,
    )
    assert engine.run(C0, train, validation, train_clusters={task: task for task in train}) == C0
    event = json.loads((tmp_path / "search_state.json").read_text())["rounds"][0]
    policy = event["gate"]["atomic_policy"]
    assert event["status"] == "gate_rejected"
    assert event["rejection_reason"] == "corrected_modification_delta_not_positive"
    assert policy["raw_metrics"]["modification_delta"] == 0.25
    assert policy["corrected_modification_delta"] == 0.0
    assert not json.loads((tmp_path / "deployment_admission.json").read_text())["admitted"]


def test_second_batch_budget_shortage_keeps_parent(tmp_path):
    class Evaluator:
        def __init__(self):
            self.seen = {}

        def evaluate(self, candidate, tasks, *, stage, seed):
            if stage == "validation":
                return [TaskRollout(EvalScore(t, "completed", int(candidate != C0), 0, 0,
                                             exposed_slots=["system_role"])) for t in tasks]
            if candidate == C0:
                return [TaskRollout(EvalScore(t, "completed", 0, 0, 0,
                                             exposed_slots=["system_role"]), instruction=t)
                        for t in tasks]
            self.seen[candidate.id] = self.seen.get(candidate.id, 0) + 1
            first = self.seen[candidate.id] == 1
            return [
                TaskRollout(
                    EvalScore(t, "error" if first else "completed",
                              None if first else 1, 0, 0,
                              exposed_slots=["system_role"]),
                    instruction=t,
                )
                for t in tasks
            ]

    engine = GepaEngine(
        Evaluator(), ReflectiveMutator(lambda prompt: '{"system_role":"rewritten"}'),
        tmp_path, seed=7, config_sha256="cfg", max_candidates=1, max_eval_calls=4,
        minibatch_size=2, gate_mode="second_batch",
        second_batch=dict(trigger_valid_fraction=0.5, required_coverage=0.5,
                          noise_band={"reward": 0.0}),
    )
    best = engine.run(C0, ["a", "b", "c", "d"], ["v"],
                      train_clusters={"a": "ca", "b": "cb", "c": "cc", "d": "cd"})
    assert best == C0
    event = json.loads((tmp_path / "search_state.json").read_text())["rounds"][0]
    assert event["status"] == "insufficient_evidence"


def test_tool_slot_mutation_context_merge_and_frozen_slots(tmp_path):
    from gepa import SlotSpec, tool_slot_name
    from gepa.types import SPECS

    bash_slot = tool_slot_name("bash")
    view_slot = tool_slot_name("view_xlsx")
    tool_ctx = {"tool_name": "view_xlsx", "mode": "append", "base_description": "view", "parameters": {"file_path": {"type": "string", "required": True}}}
    frozen_specs = tuple(
        SlotSpec(s.name, s.max_chars, editable=False) for s in SPECS
    ) + (
        SlotSpec(bash_slot, 1200, allow_empty=True, editable=True, context={"tool_name": "bash", "mode": "append"}),
        SlotSpec(view_slot, 1200, allow_empty=True, editable=True, context=tool_ctx),
    )
    c0 = Candidate("c0", dict.fromkeys(SLOT_NAMES, "x") | {bash_slot: "", view_slot: ""})
    assert validate(dict(c0.slots, system_role="edited"), frozen_specs, parent=c0, target_slots=["system_role"]) == (
        False,
        "frozen slot edited in system_role",
    )

    seen_requests = []

    def reflect(prompt):
        req = json.loads(prompt)
        seen_requests.append(req)
        key = next(iter(req["slots"]))
        if key == view_slot:
            assert set(req["tool_context"]) == {view_slot}
            return json.dumps({view_slot: "Check sheet names first."})
        assert "tool_context" not in req
        return json.dumps({key: "Verify exit codes."})

    rollout = TaskRollout(
        EvalScore("t", "completed", 0, 0, 0, exposed_slots=("system_role", view_slot)),
        instruction="check workbook",
    )
    attempts = []
    child = ReflectiveMutator(reflect, specs=frozen_specs).propose(c0, [rollout], 1, Random(0), attempts)
    assert child is not None and child.updated_slots == (view_slot,)
    assert len(seen_requests) == 1 and seen_requests[0]["tool_context"][view_slot] == tool_ctx

    archive = ParetoArchive()
    archive.add(c0, [EvalScore("x", "completed", 0, 0, 0), EvalScore("y", "completed", 0, 0, 0)])
    left = Candidate("c1", dict(c0.slots, **{bash_slot: "Quote paths."}), ("c0",), generation=1)
    right = Candidate("c2", dict(c0.slots, **{view_slot: "Inspect sheets."}), ("c0",), generation=2)
    archive.add(left, [EvalScore("x", "completed", 1, 1, 1), EvalScore("y", "completed", 0, 0, 0)])
    archive.add(right, [EvalScore("x", "completed", 0, 0, 0), EvalScore("y", "completed", 1, 1, 1)])
    merged = SystemAwareMerger(slot_names=(bash_slot, view_slot)).propose(archive, 3, set())
    assert merged is not None
    assert merged.slots[bash_slot] == "Quote paths." and merged.slots[view_slot] == "Inspect sheets."
    assert merged.slots["system_role"] == "x"
