"""Static <agent_skill> prefix injection and outbound exposure auditing."""

from __future__ import annotations

import json
from hashlib import sha256

from skillopt.types import digest

from .manifest import SkillOptContextConfig


def _visible_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def render_skill_block(skill_markdown: str) -> str:
    return "<agent_skill>\n" + skill_markdown.strip() + "\n</agent_skill>"


def audit_outbound_skill_exposure(messages: list[dict], skill_markdown: str, index: int, placement: str) -> dict:
    block = render_skill_block(skill_markdown)
    positions: list[int] = []
    lengths: list[int] = []
    expected_role = "system" if placement == "system" else "user"
    for i, message in enumerate(messages):
        content = _visible_text(message)
        if block in content:
            positions.append(i)
            lengths.append(len(block))
    surviving = max(lengths, default=0)
    expected_present = any(messages[i].get("role") == expected_role for i in positions)
    return {
        "call_index": index,
        "messages_sha256": sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest(),
        "placement": placement,
        "exposed": bool(surviving == len(block) and expected_present),
        "roles": [messages[i]["role"] for i in positions],
        "message_indices": positions,
        "surviving_chars": surviving,
        "surviving_ratio": surviving / len(block) if block else 0.0,
    }


class SkillOptContextRuntime:
    """Inject a single trained skill.md into system or instance prompt and audit outbound calls."""

    def __init__(self, options: dict):
        self.config = SkillOptContextConfig.model_validate(options)
        self.log: list[dict] = []

    def templates(self, prompts: dict) -> dict:
        result = dict(prompts)
        missing = {"system_template", "instance_template"} - result.keys()
        if missing:
            raise ValueError(f"SkillOpt requires prompt skeleton fields: {sorted(missing)}")
        target = "system_template" if self.config.placement == "system" else "instance_template"
        block = "\n" + render_skill_block(self.config.skill_markdown or "")
        # Emit as a Jinja JSON string literal so code braces or '{{' in skill.md never fail template parsing.
        literal = "{{ " + json.dumps(block, ensure_ascii=False) + " }}"
        result[target] = result[target] + "\n" + literal
        return result

    def before_prepare(self, messages: list[dict]) -> None:
        return None

    def outbound(self, prepared: list[dict]) -> list[dict]:
        return prepared

    def audit(self, messages: list[dict]) -> None:
        self.log.append(
            audit_outbound_skill_exposure(
                messages,
                self.config.skill_markdown or "",
                len(self.log) + 1,
                self.config.placement,
            )
        )

    def serialize(self) -> dict:
        return {
            "placement": self.config.placement,
            "seed_preset": self.config.seed_preset,
            "skill_sha256": digest(self.config.skill_markdown or ""),
            "exposure_log": list(self.log),
        }
