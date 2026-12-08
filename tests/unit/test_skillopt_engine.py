"""Unit tests for the pure-stdlib src/skillopt package."""

import ast
import json
import sys
from pathlib import Path

import pytest

from skillopt import (
    APPENDIX_END,
    APPENDIX_START,
    SLOW_END,
    SLOW_START,
    AtomicPatch,
    EvalScore,
    SkillCandidate,
    SkillOptTrainer,
    SkillReflector,
    SkillSpec,
    SlowUpdater,
    TaskRollout,
    aggregate_patches,
    apply_atomic_patches,
    compute_learning_rate,
    normalize_skill_markdown,
    parse_skill_regions,
    partition_rollouts,
    update_appendix_region,
    update_slow_region,
    validate_skill_markdown,
)


def test_stdlib_boundary():
    for path in Path("src/skillopt").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                assert node.module.split(".")[0] in sys.stdlib_module_names, (path, node.module)
            if isinstance(node, ast.Import):
                assert all(n.name.split(".")[0] in sys.stdlib_module_names for n in node.names), path


def test_normalize_parse_and_protected_patches():
    raw = "# Skill\n\n## Rules\n- Inspect input.xlsx.\n- Save output.xlsx."
    norm = normalize_skill_markdown(raw)
    assert norm == normalize_skill_markdown(norm)
    parsed = parse_skill_regions(norm)
    assert "## Rules" in parsed.editable_body
    assert parsed.slow_update == "" and parsed.appendix == ""

    with_slow = update_slow_region(norm, "- Always check formula references.")
    assert "Always check formula references." in parse_skill_regions(with_slow).slow_update

    patches = [
        AtomicPatch("insert_after", "- Inspect input.xlsx.", "- Verify sheet names.", "clarity", "error"),
        AtomicPatch("replace", "- Save output.xlsx.", "- Save exact Output path.", "accuracy", "error"),
        AtomicPatch("append", "", "- Run a check before submit.", "verify", "success"),
        AtomicPatch("replace", "Always check formula references.", "HACK", "touch protected", "error"),
        AtomicPatch("insert_after", SLOW_START, "- inject inside fence", "bad marker", "error"),
        AtomicPatch("append", "", "NEVER </agent_skill>", "forbidden", "error"),
    ]
    updated, applied, skipped = apply_atomic_patches(with_slow, patches)
    assert len(applied) == 3
    assert {row["reason"] for row in skipped} == {"skipped_protected_region", "forbidden_marker"}
    regions = parse_skill_regions(updated)
    assert "- Verify sheet names." in regions.editable_body
    assert "- Save exact Output path." in regions.editable_body
    assert "- Run a check before submit." in regions.editable_body
    assert regions.slow_update == "- Always check formula references."

    with_app = update_appendix_region(updated, ["Check Output exists.", "Check Output exists."])
    assert parse_skill_regions(with_app).appendix == "- Check Output exists."

    deleted, app_del, _ = apply_atomic_patches(with_app, [AtomicPatch("delete", "- Verify sheet names.")])
    assert len(app_del) == 1 and "- Verify sheet names." not in parse_skill_regions(deleted).editable_body

    too_long = normalize_skill_markdown("# Skill\n" + "x" * 8400)
    ok, reason = validate_skill_markdown(too_long, SkillSpec(max_chars=8400))
    assert not ok and "max_chars" in reason


def test_learning_rate_schedules_and_patch_aggregation():
    assert [compute_learning_rate(i, 4, learning_rate=4, min_learning_rate=2, scheduler="constant") for i in range(1, 5)] == [4, 4, 4, 4]
    assert [compute_learning_rate(i, 4, learning_rate=4, min_learning_rate=2, scheduler="linear") for i in range(1, 5)] == [4, 3, 3, 2]
    assert [compute_learning_rate(i, 4, learning_rate=4, min_learning_rate=2, scheduler="cosine") for i in range(1, 5)] == [4, 4, 2, 2]

    md = normalize_skill_markdown("# Skill\n- Rule A\n- Rule B")
    groups = [
        [
            AtomicPatch("replace", "- Rule A", "- Rule A (from success)", source="success"),
            AtomicPatch("append", "", "- Rule C", source="success"),
            AtomicPatch("append", "", "- Rule D (long explanation)", source="success"),
        ],
        [
            AtomicPatch("replace", "- Rule A", "- Rule A (err)", source="error"),
            AtomicPatch("append", "", "- Rule C", source="error"),
        ],
    ]
    merged_md, applied, skipped = aggregate_patches(groups, md, budget=2)
    assert len(applied) == 2
    assert "- Rule A (err)" in merged_md
    assert "- Rule C" in merged_md
    assert any(row["reason"] == "conflict_with_higher_priority_patch" for row in skipped)
    assert any(row["reason"] == "budget_clipped" for row in skipped)


def test_partition_reflector_retries_and_overflow_propagation():
    r_pass = TaskRollout(EvalScore("t1", "completed", 1.0, 1.0, 1.0, delivery="delivered"))
    r_part = TaskRollout(EvalScore("t2", "completed", 0.0, 0.4, 0.98, delivery="delivered"))
    r_fail = TaskRollout(EvalScore("t3", "completed", 0.0, 0.0, 1.0, delivery="missing"))
    r_err = TaskRollout(EvalScore("t4", "error", None))

    pos_bin, neg_bin = partition_rollouts([r_pass, r_part, r_fail, r_err], positive_criterion="binary_pass")
    assert [r.score.task_id for r in pos_bin] == ["t1"]
    assert [r.score.task_id for r in neg_bin] == ["t2", "t3"]

    pos_part, neg_part = partition_rollouts([r_pass, r_part, r_fail, r_err], positive_criterion="partial_progress")
    assert [r.score.task_id for r in pos_part] == ["t1", "t2"]
    assert [r.score.task_id for r in neg_part] == ["t3"]

    pos_only, neg_only = partition_rollouts([r_pass, r_part, r_fail], failure_only=True)
    assert pos_only == [] and [r.score.task_id for r in neg_only] == ["t2", "t3"]

    prompts = []
    def retry_client(prompt):
        prompts.append(json.loads(prompt))
        if len(prompts) == 1:
            return "not json"
        return json.dumps({"patches": [{"op": "append", "target": "", "content": "- Check path."}], "execution_lapses": ["Verify output."]})

    s0 = SkillCandidate("s0", normalize_skill_markdown("# Skill\n- Base"))
    attempts = []
    groups, lapses = SkillReflector(
        retry_client, minibatch_size=4, use_protected_appendix=True, output_retries=2
    ).reflect(s0, [r_fail], budget=2, attempts=attempts)
    assert len(attempts) == 2 and "correction" in prompts[1]
    assert len(groups) == 1 and lapses == ["Verify output."]

    # Non-format errors (e.g. context overflow RuntimeError) must never be swallowed by output retries.
    def overflow_client(_prompt):
        raise RuntimeError("ContextWindowExceededError")

    with pytest.raises(RuntimeError, match="ContextWindowExceededError"):
        SkillReflector(overflow_client, output_retries=2).reflect(s0, [r_fail], budget=2)


def test_trainer_gate_rejected_buffer_slow_update_budget_and_resume(tmp_path):
    s0 = SkillCandidate("s0", normalize_skill_markdown("# Skill\n- Base instruction."))
    train_ids = [f"tr_{i:02d}" for i in range(16)]
    val_ids = [f"va_{i:02d}" for i in range(16)]

    class FakeEvaluator:
        def __init__(self):
            self.calls = []

        def evaluate(self, candidate, tasks, *, stage, seed):
            self.calls.extend((stage, candidate.sha256, t) for t in tasks)
            md = candidate.markdown
            # Step 1 ("- Good rule") improves; Step 2 ("- Bad rule") degrades; Slow Updates improve further.
            if "- Good rule" in md and "- Bad rule" not in md:
                if "Epoch 2 Slow rule" in md:
                    reward = 0.9
                elif "Epoch 1 Slow rule" in md:
                    reward = 0.75
                else:
                    reward = 0.5
            elif "- Bad rule" in md:
                reward = 0.25
            else:
                reward = 0.25
            return [
                TaskRollout(
                    EvalScore(
                        t,
                        "completed",
                        reward,
                        reward,
                        1.0,
                        skill_exposed=True,
                        surviving_ratio=1.0,
                        delivery="delivered",
                    ),
                    category="Debugging",
                    instruction=t,
                )
                for t in tasks
            ]

    reflect_prompts = []

    def fake_client(prompt):
        payload = json.loads(prompt)
        if "current_slow_guidance" in payload:
            epoch = payload["epoch"]
            return json.dumps({"slow_guidance": f"- Epoch {epoch} Slow rule.", "meta_skill": f"Meta epoch {epoch}"})
        reflect_prompts.append(payload)
        md = payload["editable_skill"]
        if "- Good rule" not in md:
            return json.dumps({"patches": [{"op": "append", "target": "", "content": "- Good rule", "rationale": "improve"}]})
        if "rejected_edits" not in payload:
            return json.dumps({"patches": [{"op": "append", "target": "", "content": "- Bad rule", "rationale": "regresses"}]})
        return json.dumps({"patches": []})

    ev = FakeEvaluator()
    reflector = SkillReflector(ev_client := fake_client, minibatch_size=4, failure_only=True)
    slow = SlowUpdater(ev_client, use_slow_update=True, use_meta_skill=True)
    trainer = SkillOptTrainer(
        ev,
        reflector,
        slow,
        tmp_path,
        config_sha256="cfg",
        seed=42,
        num_epochs=2,
        steps_per_epoch=2,
        train_batch_size=8,
        max_eval_calls=128,
    )
    best = trainer.run(s0, train_ids, val_ids)

    assert "- Good rule" in best.markdown
    assert "- Bad rule" not in best.markdown
    assert "Epoch 2 Slow rule" in best.markdown
    assert (tmp_path / "best_skill.md").read_text().strip() == best.markdown.strip()
    assert {p.stem for p in (tmp_path / "checkpoints").glob("*.json")} == {"dose_0", "dose_half", "dose_full"}

    rejected = json.loads((tmp_path / "rejected_edits.json").read_text())
    assert len(rejected) == 1 and rejected[0]["reason"] == "val_gate_rejected"
    # Verify negative feedback buffer was forwarded to subsequent analyst calls.
    assert any("rejected_edits" in req for req in reflect_prompts)
    # Verify exact budget cap (initial 16 val + <=128 search calls).
    cache_entries = json.loads((tmp_path / "eval_cache.json").read_text())
    assert len(cache_entries) <= 16 + 128

    # Resume is idempotent and performs zero additional evaluations or LLM calls.
    calls_before = len(ev.calls)
    prompts_before = len(reflect_prompts)
    resumed = trainer.run(s0, train_ids, val_ids, resume=True)
    assert resumed.sha256 == best.sha256
    assert len(ev.calls) == calls_before and len(reflect_prompts) == prompts_before
