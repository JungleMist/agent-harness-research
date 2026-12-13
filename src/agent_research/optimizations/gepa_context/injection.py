"""Slot text enters fixed templates as a quoted constant. Reminders are outbound only."""

import json
import re
from hashlib import sha256

from .manifest import GepaContextConfig


def _visible_text(message):
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def audit_outbound_exposure(messages, slots, index, trigger, raw=()):
    # For truncated tools, credit only a prefix/suffix at the original slot boundary.
    # Arbitrary shared words in unrelated tool output do not establish partial survival.
    original = {
        m["tool_call_id"]: _visible_text(m) for m in raw if m.get("role") == "tool" and m.get("tool_call_id")
    }
    exposures = {}
    for name, text in slots.items():
        positions, lengths = [], []
        for i, message in enumerate(messages):
            content = _visible_text(message)
            length = len(text) if text in content else 0
            source = original.get(message.get("tool_call_id"), "")
            if not length and text in source:
                offset = source.rfind(text)
                # Only examine the part near the slot, even for very long raw tool results.
                anchor = source[max(0, offset - 24) : offset]
                if anchor and anchor in content:
                    candidate = content.rsplit(anchor, 1)[1]
                    length = next(
                        (n for n, (a, b) in enumerate(zip(text, candidate)) if a != b),
                        min(len(text), len(candidate)),
                    )
                if source.endswith(text):
                    suffix = next(
                        (n for n, (a, b) in enumerate(zip(reversed(content), reversed(text))) if a != b),
                        min(len(text), len(content)),
                    )
                    length = max(length, suffix)
            if length:
                positions.append(i)
                lengths.append(length)
        surviving = max(lengths, default=0)
        exposures[name] = dict(
            exposed=surviving == len(text),
            roles=[messages[i]["role"] for i in positions],
            message_indices=positions,
            surviving_chars=surviving,
            surviving_ratio=surviving / len(text),
        )
    return dict(
        call_index=index,
        messages_sha256=sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
        trigger_event=trigger,
        slots=exposures,
    )


class GepaContextRuntime:
    def __init__(self, options):
        self.config = GepaContextConfig.model_validate(options)
        self.log = []
        self.pending = None
        self.pending_id = None
        self.fired = False
        self.raw = ()

    def templates(self, prompts):
        result = dict(prompts)
        mapping = {
            "system_template": "system_role",
            "instance_template": "task_framing",
            "format_error_template": "format_recovery",
            "next_step_error_template": "tool_error_recovery",
            "next_step_truncated_observation_template": "tool_error_recovery",
            "next_step_no_output_template": "tool_error_recovery",
        }
        if missing := mapping.keys() - result.keys():
            raise ValueError(f"GEPA requires prompt skeleton fields: {sorted(missing)}")
        for field, slot in mapping.items():
            literal = "{{ " + json.dumps(self.config.slots[slot], ensure_ascii=False) + " }}"
            result[field] = result[field] + "\n" + literal
        return result

    def before_prepare(self, messages, *, completed_ids=None):
        """Match a completed batch in declaration order, independent of result arrival."""
        self.raw = messages
        self.pending = None
        self.pending_id = None
        if self.fired or not messages:
            return
        if completed_ids is None:
            if messages[-1]["role"] != "tool":
                return
            completed_ids = [messages[-1].get("tool_call_id")]
        if not completed_ids:
            return
        results = {m.get("tool_call_id"): m for m in messages if m["role"] == "tool"}
        calls = {c["id"]: c["function"] for m in messages if m["role"] == "assistant"
                 for c in m.get("tool_calls") or []}
        for key in completed_ids:
            if key not in results or key not in calls:
                continue
            fn = calls[key]
            bash = fn["name"] in ("bash", "Bash")
            args = str(fn.get("arguments", ""))
            read = bash and re.search(r"load_workbook|read_excel", args) and "input.xlsx" in args
            trigger = self.config.trigger
            if (
                trigger == "after_first_view_xlsx"
                and (fn["name"] == "view_xlsx" or read)
                and results[key].get("extra", {}).get("returncode") == 0
            ) or (trigger == "after_first_bash" and bash):
                self.pending = trigger
                self.pending_id = key
                self.fired = True
                break

    def outbound(self, prepared):
        if not self.pending:
            return prepared
        for i in reversed(range(len(prepared))):
            message = prepared[i]
            if message["role"] != "tool" or message.get("tool_call_id") != self.pending_id:
                continue
            suffix = "\n<state_reminder>" + self.config.slots["turn_state_reminder"] + "</state_reminder>"
            content = message.get("content")
            if isinstance(content, list):
                content = [*content, {"type": "text", "text": suffix}]
            else:
                content = (content or "") + suffix
            return [*prepared[:i], dict(message, content=content), *prepared[i + 1:]]
        return prepared

    def audit(self, messages):
        self.log.append(
            audit_outbound_exposure(messages, self.config.slots, len(self.log) + 1, self.pending, self.raw)
        )
