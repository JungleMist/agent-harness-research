"""Paired task-weighted estimates; resample entire workbooks jointly across arms."""

from collections import defaultdict
from random import Random
from statistics import mean

from gepa.types import SLOT_NAMES


def interval(values, clusters, n, seed):
    grouped = defaultdict(list)
    for t, v in values.items():
        grouped[clusters[t]].append(v)
    if len(grouped) < 2:
        return None
    rng = Random(seed)
    groups = [(sum(g), len(g)) for g in grouped.values()]
    draws = []
    for _ in range(n):
        sums, sizes = zip(*rng.choices(groups, k=len(groups)))
        draws.append(sum(sums) / sum(sizes))
    draws.sort()
    return [draws[round((n - 1) * p)] for p in (0.025, 0.975)]


def paired(control, treatment, clusters, *, metric="reward", n_bootstrap=10000, seed=42):
    if metric not in {"reward", "modification_accuracy", "regression_accuracy"}:
        raise ValueError("Unsupported primary metric")
    tasks = set(clusters)
    if set(control) != tasks or set(treatment) != tasks or not tasks:
        raise ValueError("Expected a record for every dispatched task in both arms")
    differences, lower, upper = {}, [], []
    for t in sorted(tasks):
        a, b = getattr(control[t], metric), getattr(treatment[t], metric)
        if a is not None and b is not None:
            differences[t] = 100 * (b - a)
        if metric != "reward":
            continue
        lower.append(100 * ((0 if b is None else b) - (1 if a is None else a)))
        upper.append(100 * ((1 if b is None else b) - (0 if a is None else a)))
    secondary = {}
    for key in (
        "modification_accuracy",
        "regression_accuracy",
        "steps",
        "input_tokens",
        "output_tokens",
        "wall_seconds",
        "cost",
        "truncated",
        "compacted",
        *SLOT_NAMES,
    ):

        def get(score):
            if key in SLOT_NAMES and not score.exposure_measured:
                return None
            return (key in score.exposed_slots) if key in SLOT_NAMES else getattr(score, key)

        ds = [
            get(treatment[t]) - get(control[t])
            for t in tasks
            if get(treatment[t]) is not None and get(control[t]) is not None
        ]
        secondary[key] = {"delta": mean(ds) if ds else None, "pairs": len(ds)}

    def arm(scores):
        vals = [s.reward for s in scores.values() if s.reward is not None]
        chosen = [getattr(s, metric) for s in scores.values() if getattr(s, metric) is not None]
        return {
            "pass_rate": mean(vals) if vals else None,
            "scoring_coverage": len(vals) / len(tasks),
            "primary_mean": mean(chosen) if chosen else None,
        }

    return dict(
        primary_metric=metric,
        control=arm(control),
        treatment=arm(treatment),
        pairs=len(differences),
        dispatched=len(tasks),
        task_delta_pp=differences,
        delta_pp=mean(differences.values()) if differences else None,
        wins=sum(v > 0 for v in differences.values()),
        losses=sum(v < 0 for v in differences.values()),
        ties=sum(v == 0 for v in differences.values()),
        manski_pp=[mean(lower), mean(upper)] if metric == "reward" else None,
        cluster_ci_pp=interval(differences, clusters, n_bootstrap, seed),
        secondary=secondary,
    )


def interaction(a0, a1, b0, b1, clusters, *, metric="reward", n_bootstrap=10000, seed=42):
    rows = {}
    for t in sorted(clusters):
        a, x, b, y = [getattr(arm[t], metric) for arm in (a0, a1, b0, b1)]
        if None not in (a, x, b, y):
            rows[t] = (100 * (x - a), 100 * (b - a), 100 * ((y - b) - (x - a)))
    result = {}
    for i, key in enumerate(("a_search", "baseline_timing", "interaction")):
        values = {t: r[i] for t, r in rows.items()}
        result[key] = dict(
            delta_pp=mean(values.values()) if values else None,
            cluster_ci_pp=interval(values, clusters, n_bootstrap, seed),
            pairs=len(rows),
        )
    result["primary_metric"] = metric
    return result
