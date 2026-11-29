"""Evolution action: render an RSI AgentState into a subject's system template for one task."""
import hashlib
import json
import re

from rsi import AgentState

from agent_research.optimizations.self_improvement.records import category


def _literal(text):
    # The template is Jinja-rendered; RSI text must stay literal.
    return text.replace("{", "{{ '{' }}")


def apply_state(config, task, path, *, smoke):
    """Append routed lessons and guidance blocks; return provenance for the run metadata."""
    raw = path.read_bytes()
    state = AgentState.from_dict(json.loads(raw))
    if state.metadata.get("engineering_smoke") is not smoke:
        raise ValueError("RSI state smoke mode does not match this run")
    guidance = state.guidance(category(task))
    literal = ""
    if guidance.lessons:
        lines = []
        for item in guidance.lessons:
            condition = re.sub(r"^(?:when\s+)+", "", item.lesson.condition.strip(), flags=re.IGNORECASE)
            lines.append(f"- When {condition}: {item.lesson.action}")
        literal += "\n\nPrior experience (apply only when relevant):\n" + "\n".join(lines)
    if guidance.blocks:
        literal += "\n\nWorkflow guidance:\n" + "\n".join(
            f"- {block.slot.replace('_', ' ')}: {block.text}" for block in guidance.blocks)
    if literal:
        template = config["agent"]["system_template"] + _literal(literal)
        config["agent"]["system_template"] = template
        if "prompts" in config:
            config["prompts"]["system_template"] = template
    return {"rsi_state": {"sha256": hashlib.sha256(raw).hexdigest(), "round": state.metadata.get("round"),
                          "lesson_ids": [item.id for item in guidance.lessons],
                          "blocks": [block.slot for block in guidance.blocks]}}
