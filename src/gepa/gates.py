"""Replayable paired training gates for style-preserving atomic edits."""

from statistics import mean


FULL_TOLERANCE = 1e-9


def _valid(score):
    if score.get("status") != "completed" or score.get("reward") is None:
        return False
    if score.get("reward_only"):
        return True
    return (
        score.get("modification_accuracy") is not None
        and score.get("regression_accuracy") is not None
    )


def _complete(score):
    return _valid(score) and (
        score.get("reward_only")
        or score.get("target_style_preservation") is not None
    )


def _delta(child, parent, field):
    return child[field] - parent[field]


def _mean_delta(rows, field):
    return mean(_delta(row["child"], row["parent"], field) for row in rows)


def _old_decision(rows):
    child_rank = (
        mean(row["child"]["reward"] for row in rows),
        mean(
            (row["child"]["modification_accuracy"] + row["child"]["regression_accuracy"]) / 2
            for row in rows
        ),
    )
    parent_rank = (
        mean(row["parent"]["reward"] for row in rows),
        mean(
            (row["parent"]["modification_accuracy"] + row["parent"]["regression_accuracy"]) / 2
            for row in rows
        ),
    )
    return child_rank > parent_rank


def evaluate_atomic_gate(pairs, *, mode="proposed", min_paired_tasks=3, tolerance=FULL_TOLERANCE):
    """Return an auditable old, retention-only, or proposed train-gate decision.

    Each pair has task_id, parent, and child score mappings. A proposed acceptance
    means "proceed to validation", never deployment. Incomplete preservation data
    suspends the proposed gate rather than silently shrinking its denominator.
    """
    if mode not in {"old", "retention_only", "proposed"}:
        raise ValueError("Unknown atomic gate mode")
    if min_paired_tasks < 1 or tolerance < 0:
        raise ValueError("Invalid gate configuration")

    task_ids = [row["task_id"] for row in pairs]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate task IDs")
    valid = [row for row in pairs if _valid(row["parent"]) and _valid(row["child"])]
    incomplete = [row["task_id"] for row in valid if not (
        _complete(row["parent"]) and _complete(row["child"])
    )]
    complete = [row for row in valid if row["task_id"] not in set(incomplete)]
    result = {
        "mode": mode,
        "decision": "reject",
        "action": "stop",
        "reasons": [],
        "tasks": task_ids,
        "valid_pairs": len(valid),
        "complete_pairs": len(complete),
        "incomplete_preservation_tasks": incomplete,
        "min_paired_tasks": min_paired_tasks,
        "tolerance": tolerance,
    }
    if len(valid) < min_paired_tasks:
        result.update(decision="suspend", reasons=["insufficient_paired_tasks"])
        return result
    if incomplete and mode == "proposed":
        result.update(decision="suspend", reasons=["missing_preservation_score"])
        return result

    rows = valid if mode != "proposed" else complete
    old_accept = _old_decision(rows)
    reward_delta = _mean_delta(rows, "reward")
    continuous_delta = mean(
        _delta(row["child"], row["parent"], "modification_accuracy") / 2
        + _delta(row["child"], row["parent"], "regression_accuracy") / 2
        for row in rows
    )
    modification_delta = _mean_delta(rows, "modification_accuracy")
    regression_delta = _mean_delta(rows, "regression_accuracy")
    preservation_drops = [
        row["task_id"] for row in rows
        if _delta(row["child"], row["parent"], "target_style_preservation") < -tolerance
    ]
    corrected = []
    for row in rows:
        delta = _delta(row["child"], row["parent"], "modification_accuracy")
        child_preservation = row["child"]["target_style_preservation"]
        adjusted = 0.0 if delta > 0 and child_preservation < 1.0 - tolerance else delta
        corrected.append({
            "task_id": row["task_id"],
            "raw_modification_delta": delta,
            "corrected_modification_delta": adjusted,
            "child_target_style_preservation": child_preservation,
            "positive_delta_zeroed": adjusted == 0.0 and delta > 0,
        })
    corrected_modification_delta = mean(row["corrected_modification_delta"] for row in corrected)
    result.update(
        raw_metrics={
            "strict_delta": reward_delta,
            "continuous_delta": continuous_delta,
            "modification_delta": modification_delta,
            "non_target_preservation_delta": regression_delta,
        },
        old_train_accept=old_accept,
        target_style_preservation_drop_tasks=preservation_drops,
        corrected_task_metrics=corrected,
        corrected_modification_delta=corrected_modification_delta,
    )

    if mode == "old":
        result.update(
            decision="accept" if old_accept else "reject",
            action="proceed_validation" if old_accept else "stop",
            reasons=[] if old_accept else ["train_tie_or_loss"],
        )
        return result

    if mode == "retention_only":
        reasons = []
        if preservation_drops:
            reasons.append("target_style_preservation_drop")
        if regression_delta < -tolerance:
            reasons.append("non_target_preservation_drop")
        if not old_accept:
            reasons.append("train_tie_or_loss")
        accepted = not reasons
        result.update(
            decision="accept" if accepted else "reject",
            action="proceed_validation" if accepted else "stop",
            reasons=reasons,
        )
        return result

    if reward_delta < -tolerance:
        result["reasons"] = ["strict_net_negative"]
    elif reward_delta > tolerance:
        result.update(decision="accept", action="proceed_validation")
    elif continuous_delta <= tolerance:
        result["reasons"] = ["continuous_delta_not_positive"]
    elif preservation_drops:
        result["reasons"] = ["target_style_preservation_drop"]
    else:
        if corrected_modification_delta <= tolerance:
            result["reasons"].append("corrected_modification_delta_not_positive")
        if regression_delta < -tolerance:
            result["reasons"].append("non_target_preservation_drop")
        if not result["reasons"]:
            result.update(decision="accept", action="proceed_validation")
    return result


def evaluate_deployment_gate(candidate_sha256, baseline_sha256, validation_comparison):
    """Apply the frozen six-task validation deployment admission rule."""
    reasons = []
    if candidate_sha256 == baseline_sha256:
        reasons.append("candidate_equals_baseline")
    if validation_comparison.get("shared_tasks") != 6:
        reasons.append("incomplete_validation_panel")
    if validation_comparison.get("wins", 0) - validation_comparison.get("losses", 0) < 1:
        reasons.append("strict_net_win_below_one")
    for prefix, field in (
        ("child", "child_target_style_preservation"),
        ("ref", "ref_target_style_preservation"),
    ):
        if validation_comparison.get(field) is None:
            reasons.append(f"missing_{prefix}_target_style_preservation")
    for field in (
        "child_target_style_preservation",
        "ref_target_style_preservation",
        "child_non_target_preservation",
        "ref_non_target_preservation",
    ):
        if validation_comparison.get(field) is None:
            reasons.append(f"missing_{field}")
    if not any(reason.startswith("missing_") for reason in reasons):
        if (
            validation_comparison["child_target_style_preservation"]
            - validation_comparison["ref_target_style_preservation"] < -0.05 - FULL_TOLERANCE
        ):
            reasons.append("target_style_preservation_drop_over_5pp")
        if (
            validation_comparison["child_non_target_preservation"]
            - validation_comparison["ref_non_target_preservation"] < -0.05 - FULL_TOLERANCE
        ):
            reasons.append("non_target_preservation_drop_over_5pp")
    return {
        "admitted": not reasons,
        "reasons": reasons,
        "candidate_sha256": candidate_sha256,
        "baseline_sha256": baseline_sha256,
        "validation_comparison": dict(validation_comparison),
    }
