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


def effect(values, clusters, n, seed):
    return dict(
        delta_pp=mean(values.values()) if values else None,
        cluster_ci_pp=interval(values, clusters, n, seed),
        pairs=len(values),
    )


def leave_one_cluster_out(values, clusters):
    """Evaluate directional sensitivity when omitting each workbook cluster in turn."""
    cluster_ids = sorted({clusters[t] for t in values})
    if len(cluster_ids) < 2:
        return None
    per_cluster = {}
    for cid in cluster_ids:
        subset = [v for t, v in values.items() if clusters[t] != cid]
        per_cluster[cid] = mean(subset)
    vals = list(per_cluster.values())
    return {
        "clusters": len(cluster_ids),
        "min_delta_pp": min(vals),
        "max_delta_pp": max(vals),
        "all_positive": all(v > 0 for v in vals),
        "omitted_cluster_delta_pp": per_cluster,
    }


def missing_bounds_pp(control, treatment, tasks):
    """Worst-case binary Manski bounds over all dispatched tasks."""
    if not tasks:
        return None
    lo, hi = [], []
    for t in tasks:
        c_ok = control[t].search_key is not None and control[t].reward is not None
        t_ok = treatment[t].search_key is not None and treatment[t].reward is not None
        if c_ok and t_ok:
            diff = 100 * (treatment[t].reward - control[t].reward)
            lo.append(diff)
            hi.append(diff)
        elif t_ok and not c_ok:
            lo.append(100 * (treatment[t].reward - 1.0))
            hi.append(100 * (treatment[t].reward - 0.0))
        elif c_ok and not t_ok:
            lo.append(100 * (0.0 - control[t].reward))
            hi.append(100 * (1.0 - control[t].reward))
        else:
            lo.append(-100.0)
            hi.append(100.0)
    return {"min_delta_pp": mean(lo), "max_delta_pp": mean(hi), "dispatched": len(tasks)}


def paired(control, treatment, clusters, *, n_bootstrap=10000, seed=42):
    if set(control) != set(clusters) or set(treatment) != set(clusters):
        raise ValueError("Expected a record for every dispatched task in both arms")
    tasks = sorted(
        t for t in clusters if control[t].search_key is not None and treatment[t].search_key is not None
    )

    def differences(key):
        return {
            t: 100 * (getattr(treatment[t], key) - getattr(control[t], key))
            for t in tasks
            if getattr(treatment[t], key) is not None and getattr(control[t], key) is not None
        }

    primary = differences("reward")
    continuous = differences("continuous_tiebreaker")
    comparisons = [(treatment[t].search_key, control[t].search_key) for t in tasks]
    secondary = {}
    for key in (
        "modification_accuracy",
        "regression_accuracy",
        "target_style_preservation",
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
            if key in SLOT_NAMES:
                return key in score.exposed_slots if score.exposure_measured else None
            return getattr(score, key)

        ds = [
            get(treatment[t]) - get(control[t])
            for t in tasks
            if get(treatment[t]) is not None and get(control[t]) is not None
        ]
        secondary[key] = {"delta": mean(ds) if ds else None, "pairs": len(ds)}

    outcomes = ("strict_pass", "wrong_result", "missing_output", "invalid_output", "infrastructure_missing")

    def arm(scores):
        tsp_vals = [
            scores[t].target_style_preservation
            for t in tasks
            if scores[t].target_style_preservation is not None
        ]
        accuracy_vals = [
            scores[t].continuous_tiebreaker
            for t in tasks
            if scores[t].continuous_tiebreaker is not None
        ]
        return dict(
            delivery_counts={
                outcome: sum(scores[t].delivery == outcome for t in tasks)
                for outcome in ("delivered", "missing", "invalid", "unknown")
            },
            outcome_counts_paired={
                cat: sum(scores[t].outcome_category == cat for t in tasks) for cat in outcomes
            },
            outcome_counts_dispatched={
                cat: sum(s.outcome_category == cat for s in scores.values()) for cat in outcomes
            },
            submitted=sum(scores[t].exit_status == "Submitted" for t in tasks),
            scoring_coverage=sum(s.search_key is not None for s in scores.values()) / len(scores)
            if scores
            else None,
            pass_rate=mean(scores[t].reward for t in tasks) if tasks else None,
            mean_accuracy=mean(accuracy_vals) if accuracy_vals else None,
            target_style_preservation_mean=mean(tsp_vals) if tsp_vals else None,
            excluded_tasks=[t for t in sorted(scores) if scores[t].search_key is None],
        )

    return dict(
        primary_metric="reward",
        control=arm(control),
        treatment=arm(treatment),
        dispatched=len(clusters),
        task_delta_pp=primary,
        **effect(primary, clusters, n_bootstrap, seed),
        accuracy_mean=effect(continuous, clusters, n_bootstrap, seed),
        leave_one_cluster_out=leave_one_cluster_out(primary, clusters),
        missing_bounds_pp=missing_bounds_pp(control, treatment, sorted(clusters)),
        wins=sum(b > a for b, a in comparisons),
        losses=sum(b < a for b, a in comparisons),
        ties=sum(b == a for b, a in comparisons),
        secondary=secondary,
    )


def interaction(a0, a1, b0, b1, clusters, *, n_bootstrap=10000, seed=42):
    arms = (a0, a1, b0, b1)
    tasks = sorted(t for t in clusters if all(arm[t].search_key is not None for arm in arms))

    def estimates(metric):
        rows = {}
        for t in tasks:
            a, x, b, y = [getattr(arm[t], metric) for arm in arms]
            rows[t] = (100 * (x - a), 100 * (b - a), 100 * ((y - b) - (x - a)))
        return {
            key: effect({t: row[i] for t, row in rows.items()}, clusters, n_bootstrap, seed)
            for i, key in enumerate(("a_search", "baseline_timing", "interaction"))
        }

    return dict(
        **estimates("reward"),
        accuracy_mean=estimates("continuous_tiebreaker"),
        primary_metric="reward",
        dispatched=len(clusters),
    )
