"""Offline compaction survival canary and baseline admission checks for SkillOpt."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from jinja2 import Template

from agent_research.common.llm import api_messages
from agent_research.optimizations.context_management import (
    ContextCompactionConfig,
    ContextPipeline,
)
from agent_research.prompts import render_observations
from agent_research.tools.function_calls import ParseError, parse_function_call

from .injection import SkillOptContextRuntime


def replay_skill(prompts: dict, skill_markdown: str, placement: str) -> list[dict]:
    runtime = SkillOptContextRuntime({"skill_markdown": skill_markdown, "placement": placement})
    templates = runtime.templates(prompts)
    variables = {
        "instruction": "Edit the target.",
        "spreadsheet_path": "/input.xlsx",
        "output_path": "/output.xlsx",
    }
    history = [
        {"role": role, "content": Template(templates[key]).render(**variables)}
        for role, key in (("system", "system_template"), ("user", "instance_template"))
    ]
    pipeline = ContextPipeline(
        last_n=2,
        compaction=ContextCompactionConfig(enabled=True, recent_steps=1),
        max_input_tokens=1000,
        count_tokens=lambda h: sum(100 for _ in h),
        summarize=lambda *_: "Earlier operations completed.",
        logger=logging.getLogger(__name__),
    )

    def request():
        runtime.before_prepare(history)
        prepared = pipeline.prepare(history)
        outbound = runtime.outbound(prepared)
        runtime.audit(api_messages(outbound))

    request()
    for i, (tool, rc) in enumerate((("view_xlsx", 0), ("bash", 1), ("bash", 0), ("bash", 0), ("bash", 0))):
        cid = str(i)
        action = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": tool, "arguments": "{}"}}],
            "extra": {"actions": [{"tool_call_id": cid}]},
        }
        text = "error" if rc else "done"
        history.append(action)
        history.extend(render_observations(templates, action, [{"output": text, "returncode": rc}]))
        request()
        if i == 1:
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])
            try:
                parse_function_call(response, [], templates["format_error_template"])
            except ParseError as error:
                history.append({"role": "user", "content": str(error)})
            request()
            history.pop()
    if not pipeline.compactor.covered_steps:
        raise ValueError("Canary fixture did not exercise compaction")
    return runtime.log


def run_skill_canary_check(prompts: dict, placement: str, skill_markdown: str) -> dict:
    baseline = replay_skill(prompts, skill_markdown, placement)
    canary_md = "# Canary Skill\n- Verify `__SKILLOPT_CANARY__` survives every outbound call."
    changed = replay_skill(prompts, canary_md, placement)

    unexposed = [row["call_index"] for row in baseline if not row["exposed"]]
    if unexposed:
        raise ValueError(f"SkillOpt canary lost exposure on outbound calls {unexposed}")

    changed_calls = [
        a["call_index"]
        for a, b in zip(baseline, changed, strict=True)
        if a["messages_sha256"] != b["messages_sha256"]
    ]
    expected_calls = [row["call_index"] for row in baseline]
    if changed_calls != expected_calls:
        raise ValueError(f"SkillOpt canary expected all calls {expected_calls} to change, got {changed_calls}")
    return {"changed_calls": changed_calls, "placement": placement, "exposure_log": baseline}


def baseline_admission(scores, *, smoke: bool = False) -> dict:
    eligible = [score for score in scores if score.search_key is not None]
    return {
        "measurable_tasks": len(eligible),
        "skill_exposed_tasks": sum(bool(s.skill_exposed) for s in eligible),
        "admitted": smoke
        or any(
            s.model_responded
            and s.exit_status
            and s.delivery != "unknown"
            and s.skill_exposed
            for s in eligible
        ),
    }
