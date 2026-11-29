"""Lesson, guidance-block and L2 candidate validation.

Standalone by contract: stdlib only and no package imports. The L2 coach runner copies this
file into the coach sandbox, where it runs as ``python -I schema.py CANDIDATE EVIDENCE [REWARD]``.
"""
import json
from pathlib import Path
import re
import sys

STATE_SCHEMA_VERSION = 2
MAX_LESSONS = 6
SLOTS = ("inspection_guidance", "verification_guidance")
MAX_TEXT_CHARS = 240
MAX_BLOCK_CHARS = 480
MAX_CANDIDATE_BYTES = 16_384
SUBMISSION_MARKER = "COMPLETETASKANDSUBMITFINALOUTPUT"


def _valid_text(value, limit):
    return (isinstance(value, str) and value.strip() and len(value) <= limit
            and not any(ord(c) < 32 for c in value)
            and SUBMISSION_MARKER not in re.sub(r"[^A-Z]", "", value.upper()))


def validate_lessons(items, evidence, *, max_lessons=MAX_LESSONS):
    """``evidence`` maps every citable evidence ID to its category (or None)."""
    if not isinstance(items, list) or len(items) > max_lessons:
        raise ValueError("Invalid lesson count")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"condition", "action", "category", "evidence_ids"}:
            raise ValueError(f"lessons[{index}] requires exactly condition, action, category and evidence_ids")
        for field in ("condition", "action"):
            if not _valid_text(item[field], MAX_TEXT_CHARS):
                raise ValueError(f"Invalid lesson {field} at lessons[{index}].{field}")
        refs = item["evidence_ids"]
        if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r not in evidence for r in refs):
            raise ValueError(f"Lesson must cite known evidence at lessons[{index}].evidence_ids; got {str(refs)[:120]}")
        route = item["category"]
        if route is not None and not any(route == evidence[r] for r in refs):
            raise ValueError("Lesson route lacks matching evidence")
    return items


def validate_blocks(blocks, evidence, *, allow_remove=False):
    if not isinstance(blocks, dict) or set(blocks) - set(SLOTS):
        raise ValueError(f"Unknown prompt block; blocks may contain only {SLOTS}")
    for slot, block in blocks.items():
        if block is None and allow_remove:
            continue
        if not isinstance(block, dict) or set(block) != {"text", "evidence_ids"}:
            raise ValueError(f"blocks.{slot}: expected exactly text and evidence_ids")
        if not _valid_text(block["text"], MAX_BLOCK_CHARS):
            raise ValueError("Invalid prompt block text")
        refs = block["evidence_ids"]
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in evidence for ref in refs):
            raise ValueError("Prompt block must cite known evidence")
    return blocks


def compile_candidate(candidate, l1_pack, parent):
    """Return a new state dict without mutating the parent state or the L1 pack.

    ``l1_pack`` has lessons, evidence_categories and max_lessons; ``parent`` is a state dict
    (blocks, evidence_categories) or ``{}``. An empty candidate yields L1 lessons plus parent blocks.
    """
    if not isinstance(candidate, dict) or set(candidate) - {"blocks", "lessons"}:
        raise ValueError("Unknown L2 candidate fields")
    evidence = dict(parent.get("evidence_categories", {})) | l1_pack["evidence_categories"]
    blocks = dict(parent.get("blocks", {}))
    updates = candidate.get("blocks", {})
    validate_blocks(updates, evidence, allow_remove=True)
    for key, value in updates.items():
        if value is None:
            blocks.pop(key, None)
        else:
            blocks[key] = value
    rules = candidate.get("lessons", l1_pack["lessons"])
    validate_lessons(rules, evidence, max_lessons=l1_pack["max_lessons"])
    refs = {ref for item in [*rules, *blocks.values()] for ref in item["evidence_ids"]}
    return {"schema_version": STATE_SCHEMA_VERSION, "max_lessons": l1_pack["max_lessons"],
            "lessons": rules, "blocks": blocks,
            "evidence_categories": {ref: evidence[ref] for ref in sorted(refs)}}


def load_candidate(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Coach did not produce a regular candidate file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_CANDIDATE_BYTES + 1)
    if len(raw) > MAX_CANDIDATE_BYTES:
        raise ValueError("L2 candidate exceeds size limit")
    return json.loads(raw), raw


def check_submission(candidate_path, evidence_path):
    evidence = json.loads(Path(evidence_path).read_text())
    parent = {"blocks": evidence["current_blocks"], "evidence_categories": evidence["evidence_categories"]}
    candidate, _ = load_candidate(candidate_path)
    compile_candidate(candidate, evidence["l1_pack"], parent)


def main(candidate_path, evidence_path, reward_path=None):
    try:
        check_submission(candidate_path, evidence_path)
    except ValueError as error:
        print(f"Rejected L2 candidate: {error}", file=sys.stderr)
        reward = 0
    else:
        reward = 1
    if reward_path is None:
        return 0 if reward else 1
    Path(reward_path).write_text(f"{reward}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
