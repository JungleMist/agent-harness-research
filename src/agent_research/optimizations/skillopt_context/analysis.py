"""Paired task-weighted estimates for SkillOpt reusing GEPA cluster bootstrap."""

from __future__ import annotations

from statistics import mean

from agent_research.optimizations.gepa_context.analysis import effect


def paired(control, treatment, clusters, *, n_bootstrap=10000, seed=42) -> dict:
    if set(control) != set(clusters) or set(treatment) != set(clusters):
        raise ValueError("Expected a record for every dispatched task in both arms")
    tasks = sorted(
        t for t in clusters if control[t].search_key is not None and treatment[t].search_key is not None
    )

    def differences(key):
        result = {}
        for t in tasks:
            left, right = getattr(control[t], key), getattr(treatment[t], key)
            if left is not None and right is not None:
                result[t] = 100 * (right - left)
        return result

    primary = differences("reward")
    continuous = differences("continuous_tiebreaker")
    comparisons = [(treatment[t].search_key, control[t].search_key) for t in tasks]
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
        "skill_exposed",
    ):

        def get(score):
            if key == "skill_exposed":
                return score.skill_exposed if score.exposure_measured else None
            return getattr(score, key)

        ds = [
            get(treatment[t]) - get(control[t])
            for t in tasks
            if get(treatment[t]) is not None and get(control[t]) is not None
        ]
        secondary[key] = {"delta": mean(ds) if ds else None, "pairs": len(ds)}

    def arm(scores):
        accuracy_vals = [
            scores[t].continuous_tiebreaker
            for t in tasks
            if scores[t].continuous_tiebreaker is not None
        ]
        return {
            "delivery_counts": {
                outcome: sum(scores[t].delivery == outcome for t in tasks)
                for outcome in ("delivered", "missing", "invalid", "unknown")
            },
            "submitted": sum(scores[t].exit_status == "Submitted" for t in tasks),
            "scoring_coverage": sum(s.search_key is not None for s in scores.values()) / len(scores)
            if scores
            else None,
            "pass_rate": mean(scores[t].reward for t in tasks) if tasks else None,
            "mean_accuracy": mean(accuracy_vals) if accuracy_vals else None,
            "excluded_tasks": [t for t in sorted(scores) if scores[t].search_key is None],
        }

    return {
        "primary_metric": "reward",
        "control": arm(control),
        "treatment": arm(treatment),
        "dispatched": len(clusters),
        "task_delta_pp": primary,
        **effect(primary, clusters, n_bootstrap, seed),
        "accuracy_mean": effect(continuous, clusters, n_bootstrap, seed),
        "wins": sum(b > a for b, a in comparisons),
        "losses": sum(b < a for b, a in comparisons),
        "ties": sum(b == a for b, a in comparisons),
        "secondary": secondary,
    }
