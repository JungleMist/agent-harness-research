"""Epoch-boundary slow update into the protected skill region and cross-epoch meta-skill memory."""

from __future__ import annotations

import json
from collections.abc import Sequence

from .skill import parse_skill_regions
from .types import PROTECTED_MARKERS, RejectedEdit, SkillCandidate, SkillSpec


class SlowUpdater:
    """Synthesize epoch-level longitudinal guidance and optimizer meta-skill strategy."""

    def __init__(
        self,
        client,
        *,
        use_slow_update: bool = True,
        use_meta_skill: bool = True,
        output_retries: int = 2,
        spec: SkillSpec = SkillSpec(),
    ):
        if type(output_retries) is not int or output_retries < 0:
            raise ValueError("output_retries must be a nonnegative integer")
        self.client = client
        self.use_slow_update = use_slow_update
        self.use_meta_skill = use_meta_skill
        self.retries = output_retries
        self.spec = spec

    def propose(
        self,
        current: SkillCandidate,
        epoch: int,
        epoch_events: Sequence[dict],
        rejected_buffer: Sequence[RejectedEdit],
        prior_meta_skill: str,
        attempts: list | None = None,
        before_call=None,
    ) -> tuple[str | None, str]:
        """Produce updated protected slow-guidance text and optimizer meta-skill memory."""
        if not self.use_slow_update and not self.use_meta_skill:
            return None, prior_meta_skill

        regions = parse_skill_regions(current.markdown)
        request: dict = {
            "instruction": (
                "Perform an epoch-boundary slow update for the agent skill. "
                "Synthesize high-leverage cross-batch execution principles for 'slow_guidance' "
                "(placed in a machine-protected region) and strategic optimizer lessons for 'meta_skill'. "
                "Return ONLY a JSON object with keys 'slow_guidance' (string) and 'meta_skill' (string)."
            ),
            "epoch": epoch,
            "max_slow_chars": self.spec.max_slow_chars,
            "editable_skill": regions.editable_body,
            "current_slow_guidance": regions.slow_update,
            "epoch_events": list(epoch_events),
            "rejected_edits": [r.to_dict() for r in rejected_buffer[-6:]],
            "prior_meta_skill": prior_meta_skill,
        }

        for _ in range(self.retries + 1):
            if before_call is not None:
                before_call()
            reply = self.client(json.dumps(request, ensure_ascii=False))
            attempt = {"analyst": "slow_update", "epoch": epoch, "raw": reply}
            if attempts is not None:
                attempts.append(attempt)
            try:
                data = json.loads(reply)
                if not isinstance(data, dict):
                    raise ValueError("Slow update response must be a JSON object")
                slow_guidance = data.get("slow_guidance", "")
                meta_skill = data.get("meta_skill", prior_meta_skill)
                if not isinstance(slow_guidance, str) or not isinstance(meta_skill, str):
                    raise ValueError("'slow_guidance' and 'meta_skill' must be strings")
                slow_clean = slow_guidance.strip()
                if len(slow_clean) > self.spec.max_slow_chars:
                    raise ValueError(
                        f"slow_guidance exceeds max_slow_chars ({len(slow_clean)} > {self.spec.max_slow_chars})"
                    )
                for marker in (*PROTECTED_MARKERS, *self.spec.forbidden_markers):
                    if marker in slow_clean:
                        raise ValueError(f"slow_guidance contains forbidden marker {marker!r}")
                out_slow = slow_clean if (self.use_slow_update and slow_clean) else None
                out_meta = meta_skill.strip() if self.use_meta_skill else prior_meta_skill
                return out_slow, out_meta
            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as error:
                attempt["error"] = str(error)
                request["correction"] = str(error)
                continue
        return None, prior_meta_skill
