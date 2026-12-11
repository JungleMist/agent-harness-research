import json
from itertools import combinations

from .types import SLOT_NAMES, SPECS, Candidate
from .validation import validate


class ReflectiveMutator:
    def __init__(
        self, client, *, update_mode="targeted", feedback_mode="trajectory", output_retries=2, specs=SPECS
    ):
        if update_mode not in {"targeted", "whole_pack"} or feedback_mode not in {"trajectory", "score_only"}:
            raise ValueError("Invalid mutation mode")
        self.client, self.mode, self.feedback = client, update_mode, feedback_mode
        if type(output_retries) is not int or output_retries < 0:
            raise ValueError("output_retries must be a nonnegative integer")
        self.specs = specs
        self.retries = output_retries

    def propose(self, parent, rollouts, generation, rng, attempts, *, before_call=None):
        def exposed(records):
            return sorted({k for r in records for k in r.score.exposed_slots if k in SLOT_NAMES})

        rollouts = [r for r in rollouts if r.score.search_key is not None]
        selected = exposed(rollouts)
        if not selected:
            return None
        if self.mode == "targeted":
            failed = exposed(r for r in rollouts if r.score.reward == 0)
            priority = failed or selected
            fresh = sorted(set(priority) - set(parent.updated_slots))
            selected = [rng.choice(fresh or priority)]
        feedback = []
        for r in rollouts:
            item = dict(category=r.category, exit_status=r.exit_status, score=r.score.search_key)
            if self.feedback == "trajectory":
                item.update(
                    delivery=r.score.delivery, instruction=r.instruction, actions=r.actions, errors=r.errors
                )
                if r.diagnostics:
                    item["diagnostics"] = list(r.diagnostics)
            feedback.append(item)
        request = dict(
            instruction="Improve the instruction text. Return only a JSON object with these slot keys.",
            slots={s: parent.slots[s] for s in selected},
            feedback=feedback,
        )
        for _ in range(self.retries + 1):
            if before_call:
                before_call()
            reply = self.client(json.dumps(request))
            attempt = {"raw": reply, "target_slots": selected}
            attempts.append(attempt)
            try:
                edits = json.loads(reply)
                if not isinstance(edits, dict) or set(edits) != set(selected):
                    raise ValueError("Return exactly the requested keys")
                slots = dict(parent.slots) | edits
                ok, reason = validate(slots, self.specs, parent=parent, target_slots=selected)
                if not ok:
                    raise ValueError(reason)
            except ValueError as error:
                request["correction"] = attempt["error"] = str(error)
                continue
            changed = tuple(k for k in selected if slots[k] != parent.slots[k])
            return Candidate(f"c{generation}", slots, (parent.id,), "mutation", changed, generation)
        return None


class SystemAwareMerger:
    def propose(self, archive, generation, tried):
        def ancestors(candidate):
            found = {candidate.id}
            for p in candidate.parent_ids:
                found.update(ancestors(archive.pool[p]))
            return found

        for left, right in combinations((archive.pool[k] for k in archive.frontier()), 2):
            common = ancestors(left) & ancestors(right)
            base = max((archive.pool[k] for k in common), key=lambda c: c.generation)
            a, b = ({k for k in SLOT_NAMES if p.slots[k] != base.slots[k]} for p in (left, right))
            if a and b and not a & b:
                slots = dict(left.slots) | {k: right.slots[k] for k in b}
                child = Candidate(
                    f"c{generation}", slots, (left.id, right.id), "merge", tuple(sorted(a | b)), generation
                )
                if child.sha256 not in tried:
                    return child
        return None
