from .types import SPECS


def validate(slots, specs=SPECS, *, parent=None, target_slots=()):
    if set(slots) != {spec.name for spec in specs}:
        return False, "incorrect slot keys"
    for spec in specs:
        text = slots[spec.name]
        if (
            not isinstance(text, str)
            or len(text) > spec.max_chars
            or (not spec.allow_empty and not text.strip())
        ):
            return False, f"invalid text length in {spec.name}"
        if any(marker in text for marker in spec.forbidden_markers):
            return False, f"forbidden marker in {spec.name}"
        if parent and not spec.editable and text != parent.slots[spec.name]:
            return False, f"frozen slot edited in {spec.name}"
        if parent and spec.name not in target_slots and text != parent.slots[spec.name]:
            return False, f"unexpected edit in {spec.name}"
    return True, None
