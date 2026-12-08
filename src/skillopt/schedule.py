"""Textual learning-rate schedules capping atomic edits per training step."""

from __future__ import annotations

import math

SCHEDULERS = ("constant", "linear", "cosine")


def compute_learning_rate(
    step_index: int,
    total_steps: int,
    *,
    learning_rate: int = 4,
    min_learning_rate: int = 2,
    scheduler: str = "cosine",
) -> int:
    """Compute the integer max-edit budget L_t for 1-based step_index in [1, total_steps]."""
    if scheduler not in SCHEDULERS:
        raise ValueError(f"Unknown lr_scheduler {scheduler!r}; expected one of {SCHEDULERS}")
    if type(learning_rate) is not int or type(min_learning_rate) is not int:
        raise ValueError("learning_rate and min_learning_rate must be integers")
    if min_learning_rate < 1 or learning_rate < min_learning_rate:
        raise ValueError("Require 1 <= min_learning_rate <= learning_rate")
    if type(step_index) is not int or type(total_steps) is not int or total_steps < 1 or step_index < 1:
        raise ValueError("step_index and total_steps must be positive integers")

    if scheduler == "constant" or total_steps == 1:
        return learning_rate

    progress = min(1.0, (step_index - 1) / (total_steps - 1))
    if scheduler == "linear":
        raw = learning_rate - progress * (learning_rate - min_learning_rate)
    else:
        raw = min_learning_rate + 0.5 * (learning_rate - min_learning_rate) * (1.0 + math.cos(math.pi * progress))
    return max(min_learning_rate, min(learning_rate, round(raw)))
