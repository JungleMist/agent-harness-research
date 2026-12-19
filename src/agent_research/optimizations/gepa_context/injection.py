"""Slot text enters fixed templates as a quoted constant. Reminders are outbound only."""

import json
import re
from hashlib import sha256

from .manifest import GepaContextConfig
from .tools import apply_tool_descriptions, compute_tools_sha256


def _tools_cache_key(tools):
    return tuple(
        (
            t.get("function", {}).get("name") if isinstance(t, dict) else None,
            t.get("function", {}).get("description") if isinstance(t, dict) else None,
        )
        for t in tools
    )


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
        self.context_slots = self.config.context_slots()
        self.tool_slots = self.config.tool_slots()
        self._tools_cache = None
        self.log = []
        self.pending = None
        self.pending_id = None
        self.fired = False
        self.raw = ()

    @property
    def has_tool_slots(self) -> bool:
        return self.config.tool_descriptions_enabled and bool(self.tool_slots)

    def apply_tools(self, tools):
        if not self.has_tool_slots:
            return tools
        raw_key = _tools_cache_key(tools)
        if self._tools_cache is not None and self._tools_cache[0] == raw_key:
            return self._tools_cache[1]
        cfg = self.config.tool_descriptions
        assert cfg is not None
        effective_tools, tools_sha256, tool_exposures = apply_tool_descriptions(
            tools,
            tool_slots=self.tool_slots,
            mode=cfg.mode,
            aliases=cfg.aliases,
            separator=cfg.separator,
        )
        effective_key = _tools_cache_key(effective_tools)
        self._tools_cache = (raw_key, effective_tools, effective_key, tools_sha256, tool_exposures)
        return effective_tools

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
            literal = "{{ " + json.dumps(self.context_slots[slot], ensure_ascii=False) + " }}"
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
            suffix = "\n<state_reminder>" + self.context_slots["turn_state_reminder"] + "</state_reminder>"
            content = message.get("content")
            if isinstance(content, list):
                content = [*content, {"type": "text", "text": suffix}]
            else:
                content = (content or "") + suffix
            return [*prepared[:i], dict(message, content=content), *prepared[i + 1:]]
        return prepared

    def audit(self, messages, *, tools=None):
        entry = audit_outbound_exposure(messages, self.context_slots, len(self.log) + 1, self.pending, self.raw)
        if self.has_tool_slots:
            if tools is None:
                if self._tools_cache is not None:
                    tools_sha256, tool_exposures = self._tools_cache[3], self._tools_cache[4]
                else:
                    tools_sha256 = compute_tools_sha256(())
                    tool_exposures = {
                        slot: {
                            "exposed": False,
                            "roles": [],
                            "tool_names": [],
                            "surviving_chars": 0,
                            "surviving_ratio": 0.0,
                        }
                        for slot in self.tool_slots
                    }
            else:
                key = _tools_cache_key(tools)
                if self._tools_cache is not None and self._tools_cache[2] == key:
                    tools_sha256, tool_exposures = self._tools_cache[3], self._tools_cache[4]
                else:
                    cfg = self.config.tool_descriptions
                    assert cfg is not None
                    _, tools_sha256, tool_exposures = apply_tool_descriptions(
                        tools,
                        tool_slots=self.tool_slots,
                        mode=cfg.mode,
                        aliases=cfg.aliases,
                        separator=cfg.separator,
                    )
            entry["slots"].update(tool_exposures)
            entry["tools_sha256"] = tools_sha256
        self.log.append(entry)
