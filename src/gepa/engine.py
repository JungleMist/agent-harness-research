"""Budgeted paired search with atomic per-batch cache and round checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean

from .operators import SystemAwareMerger
from .pareto import ParetoArchive, aggregate
from .types import Candidate, EvalScore, TaskRollout, digest


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def rollout(record):
    return TaskRollout(**(record | {"score": EvalScore(**record["score"])}))


def paired_ranks(rows):
    """Return task groups shared by every candidate and their aggregate ranks."""
    paired = [
        group
        for group in zip(*rows, strict=True)
        if all(r.score.search_key is not None for r in group)
    ]
    return paired, [aggregate(r.score for r in group) for group in zip(*paired)] if paired else []


def mean_component_delta(paired, getter):
    values = []
    for group in paired:
        scores = [item.score if hasattr(item, "score") else item for item in group]
        best_parent = max(scores[:-1], key=lambda s: s.search_key)
        child_value, parent_value = getter(scores[-1]), getter(best_parent)
        if child_value is not None and parent_value is not None:
            values.append(child_value - parent_value)
    return mean(values) if values else None


class BudgetReached(Exception):
    pass


class EvalCache:
    def __init__(self, path, evaluator, config_hash, seed, limit, cost_limit, reflector):
        self.path, self.evaluator, self.namespace = path, evaluator, [config_hash, seed]
        self.limit, self.cost_limit, self.reflector = limit, cost_limit, reflector
        self.entries = read(path) if path.exists() else {}

    @property
    def calls(self):
        return sum(row["score"]["attempt_count"] for row in self.entries.values())

    def check_cost(self):
        if self.cost_limit is None:
            return
        costs = [r["score"]["cost"] for r in self.entries.values()] + list(
            getattr(self.reflector, "costs", [])
        )
        if any(c is None for c in costs):
            raise ValueError("A monetary budget requires measured costs")
        if sum(costs) >= self.cost_limit:
            raise BudgetReached

    def evaluate(self, candidate, tasks, stage):
        keys = {t: digest([*self.namespace, candidate.sha256, t]) for t in tasks}
        missing = [t for t in tasks if keys[t] not in self.entries]
        if missing:
            if self.calls + len(missing) > self.limit:
                raise BudgetReached
            self.check_cost()
            while missing:
                capacity = (self.limit - self.calls) // getattr(self.evaluator, "max_attempts_per_task", 1)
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
        return [rollout(self.entries[keys[t]]) for t in tasks]


class GepaEngine:
    def __init__(
        self,
        evaluator,
        mutator,
        output,
        *,
        config_sha256,
        seed,
        max_candidates=8,
        max_eval_calls=128,
        minibatch_size=4,
        max_cost_usd=None,
        enable_merge=True,
        gate_mode="strict",
        second_batch=None,
        budget_checkpoints=None,
    ):
        self.evaluator, self.mutator, self.root = evaluator, mutator, Path(output)
        self.config_hash, self.seed = config_sha256, seed
        self.rounds, self.limit, self.batch = max_candidates, max_eval_calls, minibatch_size
        self.cost_limit, self.merge = max_cost_usd, enable_merge and mutator.mode == "targeted"
        if gate_mode not in {"strict", "second_batch"}:
            raise ValueError("gate_mode must be strict or second_batch")
        self.gate_mode = gate_mode
        self.gate = dict(
            trigger_valid_fraction=0.5,
            required_coverage=0.5,
            max_extra_batches=1,
            noise_band={},
        ) | (second_batch or {})
        self.budget_checkpoints = sorted({int(value) for value in (budget_checkpoints or [])})
        if any(value < 0 for value in self.budget_checkpoints):
            raise ValueError("budget_checkpoints must be nonnegative")
        if min(self.rounds, self.limit, self.batch) < 1:
            raise ValueError("Search budgets must be positive")

    def run(self, initial, train, val, *, resume=False, train_clusters=None):
        if not train or not val or set(train) & set(val):
            raise ValueError("Expected nonempty disjoint train and validation tasks")
        if train_clusters is not None and (set(train_clusters) != set(train)
                                           or any(not value for value in train_clusters.values())):
            raise ValueError("train_clusters must label every training task")
        state_path = self.root / "search_state.json"
        if self.root.exists() and any(self.root.iterdir()) and not resume:
            raise FileExistsError(self.root)
        cache = EvalCache(
            self.root / "eval_cache.json",
            self.evaluator,
            self.config_hash,
            self.seed,
            self.limit + len(val),
            self.cost_limit,
            self.mutator.client,
        )
        archive = ParetoArchive()
        state = read(state_path) if state_path.exists() else {"rounds": [], "accepted": [initial.record()]}
        for record in state["accepted"]:
            c = Candidate.load(record)
            if not archive.add(c, [r.score for r in cache.evaluate(c, val, "validation")]):
                raise ValueError("No shared scored validation tasks")
        path = self.root / "checkpoints"
        save(path / "dose_0.json", initial.record())
        budget_path = path / "budget"
        saved_budgets = state.setdefault("budget_checkpoints", {})
        if 0 in self.budget_checkpoints:
            saved_budgets["0"] = dict(candidate=initial.record(), billed_task_evaluations=0,
                                       observed_at=0, checkpoint=0)
        for checkpoint, snapshot in saved_budgets.items():
            save(budget_path / f"{checkpoint}.json", snapshot)
        half_path = path / "dose_half.json"
        if "dose_half" in state:
            save(half_path, state["dose_half"])
        tried = {r.get("child", {}).get("sha256") for r in state["rounds"]} | {initial.sha256}
        exhausted = state["rounds"] and state["rounds"][-1]["status"] == "budget_exhausted"
        last_round = len(state["rounds"]) if exhausted else self.rounds
        for n in range(len(state["rounds"]) + 1, last_round + 1):
            if (cache.calls >= cache.limit and "round_start" not in state
                    and not (self.root / "proposals" / f"{n}.json").exists()):
                break
            round_start = state.get("round_start")
            if round_start is None:
                if self.gate_mode == "second_batch" and (
                    (self.root / "proposals" / f"{n}.json").exists()
                    or any("billed_after" not in row for row in state["rounds"])
                ):
                    raise ValueError("Legacy second-batch state requires replay in a fresh output")
                round_start = dict(generation=n, billed=cache.calls - len(val),
                                   candidate=archive.best().record())
                state["round_start"] = round_start
                save(state_path, state)
            best_before, billed_before = round_start["candidate"], round_start["billed"]
            rng = Random(digest([self.seed, n]))
            batch = rng.sample(sorted(train), min(len(train), self.batch))
            parent = archive.sample(rng)
            event = dict(generation=n, batch=batch, attempts=[])
            try:
                pending = self.root / "proposals" / f"{n}.json"
                if pending.exists():
                    event = read(pending)
                    child = Candidate.load(event["child"]) if "child" in event else None
                else:
                    child = (
                        SystemAwareMerger().propose(archive, n, tried) if self.merge and n % 3 == 0 else None
                    )
                    if child is None:
                        evidence = cache.evaluate(parent, batch, "train")
                        cache.check_cost()
                        child = self.mutator.propose(
                            parent, evidence, n, rng, event["attempts"], before_call=cache.check_cost
                        )
                    if child:
                        event["child"] = child.record()
                    save(pending, event)
                if child is None or child.sha256 in tried:
                    event["status"] = "invalid_or_duplicate"
                else:
                    tried.add(child.sha256)

                    candidates = [archive.pool[p] for p in child.parent_ids] + [child]
                    rows = [cache.evaluate(c, batch, "train") for c in candidates]
                    paired, ranks = paired_ranks(rows)
                    event["scored_pairs"] = len(paired)
                    event["gate"] = dict(
                        mode=self.gate_mode,
                        first_batch=batch,
                        first_batch_clusters=([train_clusters[t] for t in batch]
                                              if train_clusters is not None else None),
                        first_valid=len(paired),
                    )
                    decision = bool(ranks) and ranks[-1] > max(ranks[:-1])
                    reasons = []
                    if paired and ranks:
                        fraction = len(paired) / len(batch)
                        reward_delta = mean_component_delta(paired, lambda s: s.reward)
                        continuous_delta = mean_component_delta(paired, lambda s: s.continuous_tiebreaker)
                        event["gate"].update(
                            first_valid_fraction=fraction,
                            first_reward_delta=reward_delta,
                            first_continuous_delta=continuous_delta,
                        )
                        if fraction < float(self.gate["trigger_valid_fraction"]):
                            reasons.append("coverage_low")
                        band = self.gate.get("noise_band") or {}
                        reward_only = all(group[-1].score.reward_only for group in paired)
                        if reward_only:
                            limit = band.get("reward")
                            if (reward_delta is not None and limit is not None
                                    and abs(reward_delta) <= limit):
                                reasons.append("reward_within_noise_band")
                        elif reward_delta == 0:
                            limit = band.get("continuous")
                            if limit is not None and (
                                continuous_delta is None or abs(continuous_delta) <= limit
                            ):
                                reasons.append("continuous_within_noise_band")
                    else:
                        event["gate"]["first_valid_fraction"] = 0.0
                        if 0.0 < float(self.gate["trigger_valid_fraction"]):
                            reasons.append("coverage_low")
                    event["gate"]["trigger_reasons"] = reasons
                    blocked = False
                    if reasons and self.gate_mode == "second_batch":
                        used_clusters = ({train_clusters[t] for t in batch}
                                         if train_clusters is not None else set())
                        pool = [
                            t for t in sorted(train)
                            if t not in set(batch)
                            and (train_clusters is None or train_clusters[t] not in used_clusters)
                        ]
                        second_rng = Random(digest([self.seed, n, "second_batch"]))
                        second = second_rng.sample(pool, min(len(pool), self.batch))
                        event["gate"].update(
                            second_batch=second,
                            second_clusters=([train_clusters[t] for t in second]
                                             if train_clusters is not None else None),
                            extra_task_evaluations=0,
                        )
                        if not second:
                            event["gate"]["decision"] = "insufficient_evidence_no_second_batch"
                            blocked = True
                        else:
                            before = cache.calls
                            try:
                                rows2 = [cache.evaluate(c, second, "train") for c in candidates]
                            except BudgetReached:
                                event["gate"]["decision"] = "insufficient_evidence_budget"
                                blocked = True
                            else:
                                event["gate"]["extra_task_evaluations"] = cache.calls - before
                                combined = [
                                    {r.score.task_id: r.score for r in row + row2}
                                    for row, row2 in zip(rows, rows2, strict=True)
                                ]
                                shared = set.intersection(*(set(row) for row in combined))
                                shared = [t for t in batch + second if t in shared and all(
                                    combined[i][t].search_key is not None
                                    for i in range(len(candidates))
                                )]
                                coverage = len(shared) / max(1, len(batch) + len(second))
                                combined_ranks = [
                                    aggregate(combined[i][t] for t in shared)
                                    for i in range(len(candidates))
                                ] if shared else []
                                event["gate"].update(
                                    combined_valid=len(shared),
                                    combined_coverage=coverage,
                                    combined_reward_delta=mean_component_delta(
                                        [tuple(combined[i][t] for i in range(len(candidates)))
                                         for t in shared], lambda s: s.reward),
                                    combined_continuous_delta=mean_component_delta(
                                        [tuple(combined[i][t] for i in range(len(candidates)))
                                         for t in shared], lambda s: s.continuous_tiebreaker),
                                )
                                if coverage < float(self.gate["required_coverage"]) or not combined_ranks:
                                    event["gate"]["decision"] = "insufficient_evidence_coverage"
                                    blocked = True
                                else:
                                    decision = combined_ranks[-1] > max(combined_ranks[:-1])
                                    event["gate"]["decision"] = "accepted" if decision else "gate_rejected"
                    if not blocked:
                        if decision:
                            scores = cache.evaluate(child, val, "validation")
                            if archive.add(child, [r.score for r in scores]):
                                state["accepted"].append(child.record())
                                event["status"] = "accepted"
                            else:
                                event["status"] = "no_shared_validation_scores"
                        else:
                            event["status"] = "gate_rejected"
                    else:
                        event["status"] = "insufficient_evidence"
                        event.setdefault("gate", {})["decision"] = event["gate"].get(
                            "decision", "insufficient_evidence")
            except BudgetReached:
                event["status"] = "budget_exhausted"
            billed_after = cache.calls - len(val)
            best_after = archive.best().record()
            event.update(billed_before=billed_before, billed_after=billed_after,
                         best_before=best_before["sha256"], best_after=best_after["sha256"])
            state["rounds"].append(event)
            state.pop("round_start")
            for checkpoint in self.budget_checkpoints:
                key = str(checkpoint)
                if key not in saved_budgets and billed_before < checkpoint <= billed_after:
                    exact = billed_after == checkpoint
                    saved_budgets[key] = dict(
                        candidate=best_after if exact else best_before,
                        billed_task_evaluations=billed_after if exact else billed_before,
                        observed_at=billed_after, checkpoint=checkpoint,
                    )
            if "dose_half" not in state and not half_path.exists() and (
                2 * n >= self.rounds
                or 2 * (cache.calls - len(val)) >= self.limit
                or event["status"] == "budget_exhausted"
            ):
                state["dose_half"] = best_after
            save(state_path, state)
            for key, snapshot in saved_budgets.items():
                save(budget_path / f"{key}.json", snapshot)
            if "dose_half" in state:
                save(half_path, state["dose_half"])
            if event["status"] == "budget_exhausted":
                break
        best = archive.best().record()
        if not (path / "dose_half.json").exists():
            save(path / "dose_half.json", best)
        save(path / "dose_full.json", best)
        save(
            budget_path / "end.json",
            dict(candidate=best, billed_task_evaluations=cache.calls - len(val),
                 reached=sorted(map(int, saved_budgets)), requested=self.budget_checkpoints),
        )
        save(self.root / "candidate_pool.json", state)
        save(
            self.root / "validation_matrix.json",
            {c: {t: asdict(s) for t, s in row.items()} for c, row in archive.rows.items()},
        )
        save(
            self.root / "locked_selection.json",
            {d: read(path / f"dose_{d}.json")["sha256"] for d in ("0", "half", "full")},
        )
        save(self.root / "locked_candidate.json", best)
        return archive.best()
