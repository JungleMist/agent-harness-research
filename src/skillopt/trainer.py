"""Validation-gated SkillOpt training loop with atomic eval cache, rejected-edit buffer, and dose checkpoints."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean

from .aggregate import aggregate_patches
from .schedule import compute_learning_rate
from .skill import update_appendix_region, update_slow_region, validate_skill_markdown
from .types import EvalScore, RejectedEdit, SkillCandidate, SkillSpec, TaskRollout, digest


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path: Path):
    return json.loads(path.read_text())


def rollout_from_record(record: dict) -> TaskRollout:
    return TaskRollout(**(record | {"score": EvalScore(**record["score"])}))


def aggregate_scores(scores: Sequence[EvalScore]) -> tuple[float, ...] | None:
    """Compute lexicographic mean score key over scored tasks (reward; continuous when present)."""
    keys = [s.search_key for s in scores if s.search_key is not None]
    if not keys:
        return None
    width = max(len(key) for key in keys)
    return tuple(
        mean(key[index] if index < len(key) else 0.0 for key in keys) for index in range(width)
    )


def shared_comparison(
    parent_scores: Sequence[EvalScore],
    child_scores: Sequence[EvalScore],
) -> tuple[int, tuple[float, ...] | None, tuple[float, ...] | None]:
    """Compare parent and child on the exact intersection of scored tasks."""
    left = {s.task_id: s for s in parent_scores if s.search_key is not None}
    right = {s.task_id: s for s in child_scores if s.search_key is not None}
    shared = sorted(left.keys() & right.keys())
    if not shared:
        return 0, None, None
    return (
        len(shared),
        aggregate_scores([left[t] for t in shared]),
        aggregate_scores([right[t] for t in shared]),
    )


class BudgetReached(Exception):
    pass


class EvalCache:
    """Content-addressed evaluation cache enforcing evaluation-call and USD cost caps."""

    def __init__(self, path: Path, evaluator, config_hash: str, seed: int, limit: int, cost_limit, optimizer_client):
        self.path = path
        self.evaluator = evaluator
        self.namespace = [config_hash, seed]
        self.limit = limit
        self.cost_limit = cost_limit
        self.optimizer_client = optimizer_client
        self.entries: dict[str, dict] = read(path) if path.exists() else {}

    @property
    def calls(self) -> int:
        return sum(row["score"]["attempt_count"] for row in self.entries.values())

    def check_cost(self) -> None:
        if self.cost_limit is None:
            return
        costs = [r["score"]["cost"] for r in self.entries.values()] + list(
            getattr(self.optimizer_client, "costs", [])
        )
        if any(c is None for c in costs):
            raise ValueError("A monetary budget requires measured costs")
        if sum(costs) >= self.cost_limit:
            raise BudgetReached

    def evaluate(self, candidate: SkillCandidate, tasks: Sequence[str], stage: str) -> list[TaskRollout]:
        keys = {t: digest([*self.namespace, candidate.sha256, t]) for t in tasks}
        missing = [t for t in tasks if keys[t] not in self.entries]
        if missing:
            if self.calls + len(missing) > self.limit:
                raise BudgetReached
            self.check_cost()
            max_attempts = getattr(self.evaluator, "max_attempts_per_task", 1)
            while missing:
                capacity = (self.limit - self.calls) // max_attempts
                if capacity < 1:
                    raise BudgetReached
                size = min(capacity, 1 if self.cost_limit is not None else len(missing))
                batch, missing = missing[:size], missing[size:]
                self.check_cost()
                records = self.evaluator.evaluate(candidate, batch, stage=stage, seed=self.namespace[1])
                if sorted(r.score.task_id for r in records) != sorted(batch):
                    raise ValueError("Evaluator returned mismatched tasks")
                self.entries.update({keys[r.score.task_id]: asdict(r) for r in records})
                save(self.path, self.entries)
        return [rollout_from_record(self.entries[keys[t]]) for t in tasks]


class SkillOptTrainer:
    """Validation-gated fast/slow SkillOpt optimization loop."""

    def __init__(
        self,
        evaluator,
        reflector,
        slow_updater,
        output: Path | str,
        *,
        config_sha256: str,
        seed: int,
        num_epochs: int = 2,
        steps_per_epoch: int = 2,
        train_batch_size: int = 8,
        max_eval_calls: int = 128,
        max_cost_usd: float | None = None,
        learning_rate: int = 4,
        min_learning_rate: int = 2,
        lr_scheduler: str = "cosine",
        pre_gate_on_train: bool = False,
        spec: SkillSpec = SkillSpec(),
    ):
        if min(num_epochs, steps_per_epoch, train_batch_size, max_eval_calls) < 1:
            raise ValueError("Training budgets must be positive")
        self.evaluator = evaluator
        self.reflector = reflector
        self.slow_updater = slow_updater
        self.root = Path(output)
        self.config_hash = config_sha256
        self.seed = seed
        self.num_epochs = num_epochs
        self.steps_per_epoch = steps_per_epoch
        self.train_batch_size = train_batch_size
        self.max_eval_calls = max_eval_calls
        self.cost_limit = max_cost_usd
        self.learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.lr_scheduler = lr_scheduler
        self.pre_gate_on_train = pre_gate_on_train
        self.spec = spec

    @staticmethod
    def _rank_key(candidate: SkillCandidate, scores: Sequence[EvalScore], order_idx: int):
        agg = aggregate_scores(scores)
        if agg is None:
            return (-1.0, -1.0, -len(candidate.markdown), -order_idx)
        return (agg[0], agg[1] if len(agg) > 1 else 0.0, -len(candidate.markdown), -order_idx)

    @staticmethod
    def _write_checkpoint(ckpt_dir: Path, name: str, candidate: SkillCandidate) -> None:
        save(ckpt_dir / f"{name}.json", candidate.record())
        (ckpt_dir / f"{name}.md").write_text(candidate.markdown + "\n")

    @staticmethod
    def _epoch_batches(train: Sequence[str], seed: int, epoch: int, steps_per_epoch: int, batch_size: int) -> list[list[str]]:
        pool = sorted(train)
        Random(digest([seed, "epoch", epoch])).shuffle(pool)
        n = min(len(pool), batch_size)
        batches: list[list[str]] = []
        cursor = 0
        for _ in range(steps_per_epoch):
            if cursor + n <= len(pool):
                batches.append(pool[cursor : cursor + n])
                cursor += n
            else:
                remainder = pool[cursor:]
                needed = n - len(remainder)
                Random(digest([seed, "epoch", epoch, "wrap", len(batches)])).shuffle(pool)
                extra = [t for t in pool if t not in remainder][:needed]
                batches.append(remainder + extra)
                cursor = len(extra)
        return batches

    def run(
        self,
        initial: SkillCandidate,
        train: Sequence[str],
        val: Sequence[str],
        *,
        resume: bool = False,
    ) -> SkillCandidate:
        if not train or not val or set(train) & set(val):
            raise ValueError("Expected nonempty disjoint train and validation tasks")
        ok, reason = validate_skill_markdown(initial.markdown, self.spec)
        if not ok:
            raise ValueError(f"Invalid initial skill markdown: {reason}")
        if self.root.exists() and any(self.root.iterdir()) and not resume:
            raise FileExistsError(self.root)

        state_path = self.root / "training_state.json"
        rejected_path = self.root / "rejected_edits.json"
        meta_path = self.root / "meta_skill.json"
        ckpt_dir = self.root / "checkpoints"

        cache = EvalCache(
            self.root / "eval_cache.json",
            self.evaluator,
            self.config_hash,
            self.seed,
            self.max_eval_calls + len(val),
            self.cost_limit,
            self.reflector.client,
        )

        if state_path.exists():
            state = read(state_path)
        else:
            state = {
                "events": [],
                "accepted": [initial.record()],
                "current_id": initial.id,
                "best_id": initial.id,
            }

        pool: dict[str, SkillCandidate] = {}
        val_scores: dict[str, list[EvalScore]] = {}
        for idx, rec in enumerate(state["accepted"]):
            cand = SkillCandidate.load(rec)
            pool[cand.id] = cand
            scores = [r.score for r in cache.evaluate(cand, val, "validation")]
            if idx == 0 and aggregate_scores(scores) is None:
                raise ValueError("No shared scored validation tasks for initial skill")
            val_scores[cand.id] = scores

        current = pool[state["current_id"]]
        best = max(
            enumerate(state["accepted"]),
            key=lambda item: self._rank_key(pool[item[1]["id"]], val_scores[item[1]["id"]], item[0]),
        )[1]
        best_cand = pool[best["id"]]

        self._write_checkpoint(ckpt_dir, "dose_0", initial)
        (self.root / "best_skill.md").write_text(best_cand.markdown + "\n")

        rejected_buffer: list[RejectedEdit] = (
            [RejectedEdit.from_dict(r) for r in read(rejected_path)] if rejected_path.exists() else []
        )
        meta_skill: str = read(meta_path).get("meta_skill", "") if meta_path.exists() else ""

        tried = {e.get("candidate_sha256") for e in state["events"] if e.get("candidate_sha256")} | {
            c.sha256 for c in pool.values()
        }
        completed_ids = {e["event_id"] for e in state["events"]}
        exhausted = bool(state["events"] and state["events"][-1]["status"] == "budget_exhausted")

        total_steps = self.num_epochs * self.steps_per_epoch
        use_slow = bool(self.slow_updater is not None and self.slow_updater.use_slow_update)

        def maybe_save_dose_half(status: str, *, epoch: int, step: int | None, is_epoch_end: bool) -> None:
            if (ckpt_dir / "dose_half.json").exists():
                return
            search_calls = max(0, cache.calls - len(val))
            due = (
                status == "budget_exhausted"
                or (is_epoch_end and 2 * epoch >= self.num_epochs)
                or (not use_slow and step is not None and 2 * step >= total_steps)
                or search_calls > self.max_eval_calls // 2
            )
            if due:
                self._write_checkpoint(ckpt_dir, "dose_half", best_cand)

        def accept_candidate(cand: SkillCandidate, scores: list[EvalScore]) -> None:
            nonlocal current, best_cand
            pool[cand.id] = cand
            val_scores[cand.id] = scores
            state["accepted"].append(cand.record())
            state["current_id"] = cand.id
            current = cand
            cand_rank = self._rank_key(cand, scores, len(state["accepted"]) - 1)
            best_idx = next(i for i, r in enumerate(state["accepted"]) if r["id"] == best_cand.id)
            best_rank = self._rank_key(best_cand, val_scores[best_cand.id], best_idx)
            if cand_rank > best_rank:
                best_cand = cand
                state["best_id"] = cand.id
                (self.root / "best_skill.md").write_text(best_cand.markdown + "\n")

        def record_rejection(step_id: str, epoch: int, step: int, cand: SkillCandidate, patches, p_score, c_score, reason: str) -> None:
            if not getattr(self.reflector, "use_rejected_buffer", True):
                return
            entry = RejectedEdit(
                step_id=step_id,
                epoch=epoch,
                step=step,
                candidate_sha256=cand.sha256,
                patches=tuple(patches),
                parent_score=p_score,
                candidate_score=c_score,
                reason=reason,
            )
            rejected_buffer.append(entry)
            save(rejected_path, [r.to_dict() for r in rejected_buffer])

        global_step = 0
        for epoch in range(1, self.num_epochs + 1):
            if exhausted:
                break
            batches = self._epoch_batches(train, self.seed, epoch, self.steps_per_epoch, self.train_batch_size)
            epoch_events: list[dict] = []

            for local_step, batch in enumerate(batches, start=1):
                global_step += 1
                event_id = f"e{epoch}_s{local_step}"
                if event_id in completed_ids:
                    recorded = next(e for e in state["events"] if e["event_id"] == event_id)
                    epoch_events.append(recorded)
                    continue
                pending_path = self.root / "proposals" / f"{event_id}.json"
                if cache.calls >= cache.limit and not pending_path.exists():
                    exhausted = True
                    break

                lr_budget = compute_learning_rate(
                    global_step,
                    total_steps,
                    learning_rate=self.learning_rate,
                    min_learning_rate=self.min_learning_rate,
                    scheduler=self.lr_scheduler,
                )
                event: dict = {
                    "event_id": event_id,
                    "kind": "fast_step",
                    "epoch": epoch,
                    "step": local_step,
                    "global_step": global_step,
                    "learning_rate": lr_budget,
                    "batch": batch,
                    "parent_id": current.id,
                    "attempts": [],
                }
                try:
                    if pending_path.exists():
                        event = read(pending_path)
                        child = SkillCandidate.load(event["child"]) if "child" in event else None
                    else:
                        train_rollouts = cache.evaluate(current, batch, "train")
                        cache.check_cost()
                        patch_groups, lapses = self.reflector.reflect(
                            current,
                            train_rollouts,
                            budget=lr_budget,
                            rejected_buffer=rejected_buffer,
                            meta_skill=meta_skill,
                            attempts=event["attempts"],
                            before_call=cache.check_cost,
                        )
                        updated_md, applied, skipped = aggregate_patches(
                            patch_groups, current.markdown, lr_budget, self.spec
                        )
                        if lapses and getattr(self.reflector, "use_protected_appendix", False):
                            updated_md = update_appendix_region(updated_md, lapses, self.spec)
                        event["applied_patches"] = applied
                        event["skipped_patches"] = skipped
                        event["execution_lapses"] = lapses
                        if applied or updated_md != current.markdown:
                            child = SkillCandidate(
                                id=event_id,
                                markdown=updated_md,
                                parent_id=current.id,
                                origin="step_edit",
                                epoch=epoch,
                                step=global_step,
                                applied_patches=tuple(applied),
                            )
                            event["child"] = child.record()
                            event["candidate_sha256"] = child.sha256
                        else:
                            child = None
                        save(pending_path, event)

                    if child is None or child.sha256 in tried:
                        event["status"] = "no_op_or_duplicate"
                    else:
                        tried.add(child.sha256)
                        pre_ok = True
                        if self.pre_gate_on_train:
                            p_train = [r.score for r in cache.evaluate(current, batch, "train")]
                            c_train = [r.score for r in cache.evaluate(child, batch, "train")]
                            n_shared, p_tr_agg, c_tr_agg = shared_comparison(p_train, c_train)
                            event["train_pre_gate"] = {
                                "shared": n_shared,
                                "parent": list(p_tr_agg) if p_tr_agg else None,
                                "child": list(c_tr_agg) if c_tr_agg else None,
                            }
                            if not n_shared or c_tr_agg <= p_tr_agg:
                                pre_ok = False
                                event["status"] = "train_pre_gate_rejected"
                                if p_tr_agg and c_tr_agg:
                                    record_rejection(
                                        event_id,
                                        epoch,
                                        global_step,
                                        child,
                                        child.applied_patches,
                                        p_tr_agg,
                                        c_tr_agg,
                                        "train_pre_gate_rejected",
                                    )
                        if pre_ok:
                            c_val_rollouts = cache.evaluate(child, val, "validation")
                            c_val_scores = [r.score for r in c_val_rollouts]
                            n_shared, p_agg, c_agg = shared_comparison(val_scores[current.id], c_val_scores)
                            event["val_shared_tasks"] = n_shared
                            event["parent_val_score"] = list(p_agg) if p_agg else None
                            event["child_val_score"] = list(c_agg) if c_agg else None
                            if n_shared and c_agg > p_agg:
                                accept_candidate(child, c_val_scores)
                                event["status"] = "accepted"
                            else:
                                event["status"] = "val_gate_rejected"
                                if p_agg and c_agg:
                                    record_rejection(
                                        event_id,
                                        epoch,
                                        global_step,
                                        child,
                                        child.applied_patches,
                                        p_agg,
                                        c_agg,
                                        "val_gate_rejected",
                                    )
                except BudgetReached:
                    event["status"] = "budget_exhausted"
                    exhausted = True

                state["events"].append(event)
                epoch_events.append(event)
                maybe_save_dose_half(
                    event["status"],
                    epoch=epoch,
                    step=global_step,
                    is_epoch_end=(local_step == self.steps_per_epoch and not self.slow_updater),
                )
                save(state_path, state)
                if exhausted:
                    break

            if not exhausted and self.slow_updater is not None:
                slow_id = f"e{epoch}_slow"
                if slow_id not in completed_ids:
                    pending_slow = self.root / "proposals" / f"{slow_id}.json"
                    if cache.calls >= cache.limit and not pending_slow.exists():
                        exhausted = True
                    else:
                        slow_event: dict = {
                            "event_id": slow_id,
                            "kind": "slow_update",
                            "epoch": epoch,
                            "parent_id": current.id,
                            "attempts": [],
                        }
                        try:
                            if pending_slow.exists():
                                slow_event = read(pending_slow)
                                slow_child = (
                                    SkillCandidate.load(slow_event["child"]) if "child" in slow_event else None
                                )
                                new_meta = slow_event.get("meta_skill", meta_skill)
                            else:
                                slow_guidance, new_meta = self.slow_updater.propose(
                                    current,
                                    epoch,
                                    epoch_events,
                                    rejected_buffer,
                                    meta_skill,
                                    attempts=slow_event["attempts"],
                                    before_call=cache.check_cost,
                                )
                                slow_event["slow_guidance"] = slow_guidance
                                slow_event["meta_skill"] = new_meta
                                if slow_guidance is not None:
                                    try:
                                        slow_md = update_slow_region(current.markdown, slow_guidance, self.spec)
                                    except ValueError as err:
                                        slow_event["slow_validation_error"] = str(err)
                                        slow_child = None
                                    else:
                                        slow_child = SkillCandidate(
                                            id=slow_id,
                                            markdown=slow_md,
                                            parent_id=current.id,
                                            origin="slow_update",
                                            epoch=epoch,
                                            step=global_step,
                                            applied_patches=({"op": "slow_update", "content": slow_guidance},),
                                        )
                                        slow_event["child"] = slow_child.record()
                                        slow_event["candidate_sha256"] = slow_child.sha256
                                else:
                                    slow_child = None
                                save(pending_slow, slow_event)

                            if self.slow_updater.use_meta_skill and new_meta != meta_skill:
                                meta_skill = new_meta
                                save(meta_path, {"epoch": epoch, "meta_skill": meta_skill})

                            if slow_child is None or slow_child.sha256 in tried:
                                slow_event["status"] = (
                                    "meta_only_or_no_op"
                                    if self.slow_updater.use_meta_skill or not self.slow_updater.use_slow_update
                                    else "no_op_or_duplicate"
                                )
                            else:
                                tried.add(slow_child.sha256)
                                c_val_scores = [r.score for r in cache.evaluate(slow_child, val, "validation")]
                                n_shared, p_agg, c_agg = shared_comparison(val_scores[current.id], c_val_scores)
                                slow_event["val_shared_tasks"] = n_shared
                                slow_event["parent_val_score"] = list(p_agg) if p_agg else None
                                slow_event["child_val_score"] = list(c_agg) if c_agg else None
                                if n_shared and c_agg > p_agg:
                                    accept_candidate(slow_child, c_val_scores)
                                    slow_event["status"] = "accepted"
                                else:
                                    slow_event["status"] = "slow_val_gate_rejected"
                                    if p_agg and c_agg:
                                        record_rejection(
                                            slow_id,
                                            epoch,
                                            global_step,
                                            slow_child,
                                            slow_child.applied_patches,
                                            p_agg,
                                            c_agg,
                                            "slow_val_gate_rejected",
                                        )
                        except BudgetReached:
                            slow_event["status"] = "budget_exhausted"
                            exhausted = True

                        state["events"].append(slow_event)
                        maybe_save_dose_half(slow_event["status"], epoch=epoch, step=global_step, is_epoch_end=True)
                        save(state_path, state)

        if not (ckpt_dir / "dose_half.json").exists():
            self._write_checkpoint(ckpt_dir, "dose_half", best_cand)
        self._write_checkpoint(ckpt_dir, "dose_full", best_cand)
        (self.root / "best_skill.md").write_text(best_cand.markdown + "\n")
        save(self.root / "candidate_pool.json", state)
        save(self.root / "rejected_edits.json", [r.to_dict() for r in rejected_buffer])
        save(meta_path, {"meta_skill": meta_skill})
        save(
            self.root / "validation_matrix.json",
            {cid: {s.task_id: asdict(s) for s in scores} for cid, scores in val_scores.items()},
        )
        save(
            self.root / "locked_selection.json",
            {d: read(ckpt_dir / f"dose_{d}.json")["sha256"] for d in ("0", "half", "full")},
        )
        save(self.root / "locked_candidate.json", best_cand.record())
        return best_cand
