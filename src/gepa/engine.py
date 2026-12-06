"""Budgeted paired search with atomic per-batch cache and round checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path
from random import Random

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
    ):
        self.evaluator, self.mutator, self.root = evaluator, mutator, Path(output)
        self.config_hash, self.seed = config_sha256, seed
        self.rounds, self.limit, self.batch = max_candidates, max_eval_calls, minibatch_size
        self.cost_limit, self.merge = max_cost_usd, enable_merge and mutator.mode == "targeted"
        if min(self.rounds, self.limit, self.batch) < 1:
            raise ValueError("Search budgets must be positive")

    def run(self, initial, train, val, *, resume=False):
        if not train or not val or set(train) & set(val):
            raise ValueError("Expected nonempty disjoint train and validation tasks")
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
        tried = {r.get("child", {}).get("sha256") for r in state["rounds"]} | {initial.sha256}
        exhausted = state["rounds"] and state["rounds"][-1]["status"] == "budget_exhausted"
        last_round = len(state["rounds"]) if exhausted else self.rounds
        for n in range(len(state["rounds"]) + 1, last_round + 1):
            if cache.calls >= cache.limit and not (self.root / "proposals" / f"{n}.json").exists():
                break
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
                    paired = [
                        group
                        for group in zip(*rows, strict=True)
                        if all(r.score.search_key is not None for r in group)
                    ]
                    ranks = [aggregate(r.score for r in group) for group in zip(*paired)]
                    event["scored_pairs"] = len(paired)
                    if ranks and ranks[-1] > max(ranks[:-1]):
                        scores = cache.evaluate(child, val, "validation")
                        if archive.add(child, [r.score for r in scores]):
                            state["accepted"].append(child.record())
                            event["status"] = "accepted"
                        else:
                            event["status"] = "no_shared_validation_scores"
                    else:
                        event["status"] = "gate_rejected"
            except BudgetReached:
                event["status"] = "budget_exhausted"
            state["rounds"].append(event)
            if not (path / "dose_half.json").exists() and (
                2 * n >= self.rounds
                or 2 * (cache.calls - len(val)) >= self.limit
                or event["status"] == "budget_exhausted"
            ):
                save(path / "dose_half.json", archive.best().record())
            save(state_path, state)
            if event["status"] == "budget_exhausted":
                break
        best = archive.best().record()
        if not (path / "dose_half.json").exists():
            save(path / "dose_half.json", best)
        save(path / "dose_full.json", best)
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
