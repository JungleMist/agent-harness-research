"""Dual-analyst minibatch reflection with rejected-edit negative memory."""

from __future__ import annotations

import json
from collections.abc import Sequence

from .skill import parse_skill_regions
from .types import AtomicPatch, RejectedEdit, SkillCandidate, SkillSpec, TaskRollout

POSITIVE_CRITERIA = ("binary_pass", "partial_progress")


def partition_rollouts(
    rollouts: Sequence[TaskRollout],
    *,
    positive_criterion: str = "binary_pass",
    failure_only: bool = False,
) -> tuple[list[TaskRollout], list[TaskRollout]]:
    """Split scored rollouts into positive and negative analyst pools."""
    if positive_criterion not in POSITIVE_CRITERIA:
        raise ValueError(f"Unknown positive_criterion {positive_criterion!r}; expected {POSITIVE_CRITERIA}")
    scored = [r for r in rollouts if r.score.search_key is not None]

    def is_positive(rollout: TaskRollout) -> bool:
        s = rollout.score
        if s.reward == 1.0:
            return True
        if positive_criterion == "partial_progress":
            return (
                s.delivery == "delivered"
                and (s.modification_accuracy or 0.0) > 0.0
                and (s.regression_accuracy or 0.0) >= 0.95
            )
        return False

    positives = [] if failure_only else [r for r in scored if is_positive(r)]
    negatives = [r for r in scored if not is_positive(r)]
    return positives, negatives


def _chunks(items: Sequence[TaskRollout], size: int) -> list[list[TaskRollout]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _rollout_payload(rollout: TaskRollout) -> dict:
    return {
        "category": rollout.category,
        "exit_status": rollout.exit_status,
        "delivery": rollout.score.delivery,
        "score": list(rollout.score.search_key) if rollout.score.search_key is not None else None,
        "reward_only": rollout.score.reward_only,
        "reward": rollout.score.reward,
        "modification_accuracy": rollout.score.modification_accuracy,
        "regression_accuracy": rollout.score.regression_accuracy,
        "instruction": rollout.instruction,
        "actions": list(rollout.actions),
        "errors": list(rollout.errors),
    }


class SkillReflector:
    """Error and success minibatch analysts generating bounded atomic skill patches."""

    def __init__(
        self,
        client,
        *,
        minibatch_size: int = 4,
        failure_only: bool = False,
        positive_criterion: str = "binary_pass",
        use_rejected_buffer: bool = True,
        max_rejected_history: int = 6,
        use_meta_skill: bool = True,
        use_protected_appendix: bool = False,
        output_retries: int = 2,
        spec: SkillSpec = SkillSpec(),
    ):
        if type(minibatch_size) is not int or minibatch_size < 1:
            raise ValueError("minibatch_size must be a positive integer")
        if positive_criterion not in POSITIVE_CRITERIA:
            raise ValueError(f"Unknown positive_criterion {positive_criterion!r}")
        if type(output_retries) is not int or output_retries < 0:
            raise ValueError("output_retries must be a nonnegative integer")
        if type(max_rejected_history) is not int or max_rejected_history < 0:
            raise ValueError("max_rejected_history must be a nonnegative integer")
        self.client = client
        self.minibatch_size = minibatch_size
        self.failure_only = failure_only
        self.positive_criterion = positive_criterion
        self.use_rejected_buffer = use_rejected_buffer
        self.max_rejected_history = max_rejected_history
        self.use_meta_skill = use_meta_skill
        self.use_protected_appendix = use_protected_appendix
        self.retries = output_retries
        self.spec = spec

    def _run_analyst(
        self,
        analyst_role: str,
        editable_body: str,
        batch: Sequence[TaskRollout],
        *,
        budget: int,
        rejected_buffer: Sequence[RejectedEdit],
        meta_skill: str,
        attempts: list | None,
        before_call,
    ) -> tuple[list[AtomicPatch], list[str]]:
        rejected_items = []
        if self.use_rejected_buffer and self.max_rejected_history > 0 and rejected_buffer:
            for item in rejected_buffer[-self.max_rejected_history :]:
                rejected_items.append(
                    {
                        "step_id": item.step_id,
                        "patches": list(item.patches),
                        "parent_score": list(item.parent_score),
                        "candidate_score": list(item.candidate_score),
                        "reason": item.reason,
                    }
                )

        request: dict = {
            "instruction": (
                "Analyze the agent rollouts and propose localized atomic edits to the editable markdown skill. "
                "Do not touch protected HTML comment markers. Avoid repeating patterns from rejected_edits. "
                "Return ONLY a JSON object with keys 'patches' (list of {op, target, content, rationale}) "
                "and optional 'execution_lapses' (list of short reminder strings)."
            ),
            "analyst_role": analyst_role,
            "allowed_ops": ["insert_after", "replace", "delete", "append"],
            "max_patches_hint": budget,
            "max_skill_chars": self.spec.max_chars,
            "editable_skill": editable_body,
            "rollouts": [_rollout_payload(r) for r in batch],
        }
        if rejected_items:
            request["rejected_edits"] = rejected_items
        if self.use_meta_skill and meta_skill.strip():
            request["meta_skill"] = meta_skill.strip()

        for _ in range(self.retries + 1):
            if before_call is not None:
                before_call()
            reply = self.client(json.dumps(request, ensure_ascii=False))
            attempt = {"analyst": analyst_role, "raw": reply}
            if attempts is not None:
                attempts.append(attempt)
            try:
                data = json.loads(reply)
                if not isinstance(data, dict) or "patches" not in data:
                    raise ValueError("Response JSON must be an object containing 'patches'")
                raw_patches = data["patches"]
                if not isinstance(raw_patches, list):
                    raise ValueError("'patches' must be a list")
                patches = [AtomicPatch.from_dict(item, default_source=analyst_role) for item in raw_patches]
                raw_lapses = data.get("execution_lapses") or []
                if not isinstance(raw_lapses, list) or not all(isinstance(x, str) for x in raw_lapses):
                    raise ValueError("'execution_lapses' must be a list of strings")
                lapses = [x.strip() for x in raw_lapses if x.strip()] if self.use_protected_appendix else []
                return patches, lapses
            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as error:
                attempt["error"] = str(error)
                request["correction"] = str(error)
                continue
        return [], []

    def reflect(
        self,
        parent: SkillCandidate,
        rollouts: Sequence[TaskRollout],
        *,
        budget: int,
        rejected_buffer: Sequence[RejectedEdit] = (),
        meta_skill: str = "",
        attempts: list | None = None,
        before_call=None,
    ) -> tuple[list[list[AtomicPatch]], list[str]]:
        """Run error and success minibatch analysts and return grouped patches plus appendix lapses."""
        positives, negatives = partition_rollouts(
            rollouts,
            positive_criterion=self.positive_criterion,
            failure_only=self.failure_only,
        )
        editable_body = parse_skill_regions(parent.markdown).editable_body
        patch_groups: list[list[AtomicPatch]] = []
        all_lapses: list[str] = []

        for role, pool in (("error", negatives), ("success", positives)):
            for batch in _chunks(pool, self.minibatch_size):
                patches, lapses = self._run_analyst(
                    role,
                    editable_body,
                    batch,
                    budget=budget,
                    rejected_buffer=rejected_buffer,
                    meta_skill=meta_skill,
                    attempts=attempts,
                    before_call=before_call,
                )
                if patches:
                    patch_groups.append(patches)
                if role == "error" and lapses:
                    all_lapses.extend(lapses)

        return patch_groups, all_lapses
