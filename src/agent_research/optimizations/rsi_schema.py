"""RSI candidate validation shared by the host and the standalone coach verifier."""
import json
from pathlib import Path
import re
import sys

MAX_LESSONS = 6
SLOTS = ("inspection_guidance", "verification_guidance")
MAX_BLOCK_CHARS = 480
MAX_CANDIDATE_BYTES = 16_384

def validate_lessons(items, evidence, *, max_lessons=MAX_LESSONS):
    if not isinstance(items, list) or len(items) > max_lessons:
        raise ValueError("Invalid lesson count")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"condition", "action", "category", "evidence_ids"}:
            raise ValueError(f"lessons[{index}] requires exactly condition, action, category and evidence_ids")
        for field in ("condition", "action"):
            value = item[field]
            if (not isinstance(value, str) or not value.strip() or len(value) > 240
                    or any(ord(c) < 32 for c in value)
                    or "COMPLETETASKANDSUBMITFINALOUTPUT" in re.sub(r"[^A-Z]", "", value.upper())):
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
        text, refs = block["text"], block["evidence_ids"]
        if (not isinstance(text, str) or not text.strip() or len(text) > MAX_BLOCK_CHARS
                or any(ord(c) < 32 for c in text)
                or "COMPLETETASKANDSUBMITFINALOUTPUT" in re.sub(r"[^A-Z]", "", text.upper())):
            raise ValueError("Invalid prompt block text")
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in evidence for ref in refs):
            raise ValueError("Prompt block must cite known evidence")


def compile_candidate(candidate, lessons, previous):
    """Return a new state without mutating the parent or L1 pack."""
    if not isinstance(candidate, dict) or set(candidate) - {"blocks", "lessons"}:
        raise ValueError("Unknown L2 candidate fields")
    evidence = dict(previous.get("evidence_categories", {})) | lessons["evidence_categories"]
    blocks = dict(previous.get("blocks", {}))
    updates = candidate.get("blocks", {})
    validate_blocks(updates, evidence, allow_remove=True)
    for key, value in updates.items():
        if value is None:
            blocks.pop(key, None)
        else:
            blocks[key] = value
    rules = candidate.get("lessons", lessons["lessons"])
    validate_lessons(rules, evidence, max_lessons=lessons["max_lessons"])
    refs = {ref for item in [*rules, *blocks.values()] for ref in item["evidence_ids"]}
    return {"schema_version": 1, "blocks": blocks,
            "lesson_pack": {**lessons, "lessons": rules,
                            "evidence_categories": {ref: evidence[ref] for ref in sorted(refs)}},
            "evidence_categories": {ref: evidence[ref] for ref in sorted(refs)}}


def load_candidate(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Coach did not produce a regular candidate file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_CANDIDATE_BYTES + 1)
    if len(raw) > MAX_CANDIDATE_BYTES:
        raise ValueError("L2 candidate exceeds size limit")
    return json.loads(raw), raw


def check_submission(candidate_path, evidence_path):
    evidence = json.loads(Path(evidence_path).read_text())
    previous = {"blocks": evidence["current_blocks"], "evidence_categories": evidence["evidence_categories"]}
    candidate, _ = load_candidate(Path(candidate_path))
    compile_candidate(candidate, evidence["l1_pack"], previous)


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
