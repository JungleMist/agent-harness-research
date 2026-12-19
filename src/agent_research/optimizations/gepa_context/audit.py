"""Offline canaries through the production rendering and outbound context pipeline."""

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

from gepa.types import is_tool_slot, parse_tool_slot

from .injection import GepaContextRuntime
from .manifest import SEED


def replay(prompts, slots, trigger, *, tools=None, tool_descriptions=None, optimize_context_slots=True):
    options = {"slots": slots, "trigger": trigger, "optimize_context_slots": optimize_context_slots}
    if tool_descriptions is not None:
        options["tool_descriptions"] = tool_descriptions
    runtime = GepaContextRuntime(options)
    effective_tools = runtime.apply_tools(list(tools)) if tools is not None else None
    templates = runtime.templates(prompts)
    variables = dict(
        instruction="Edit the target.", spreadsheet_path="/input.xlsx", output_path="/output.xlsx"
    )
    history = [
        dict(role=r, content=Template(templates[k]).render(**variables))
        for r, k in (("system", "system_template"), ("user", "instance_template"))
    ]
    pipeline = ContextPipeline(
        last_n=2,
        compaction=ContextCompactionConfig(enabled=True, recent_steps=1),
        max_input_tokens=1000,
        count_tokens=lambda h: sum(100 for m in h),
        summarize=lambda *_: "Earlier operations completed.",
        logger=logging.getLogger(__name__),
    )

    def request():
        runtime.before_prepare(history)
        runtime.audit(api_messages(runtime.outbound(pipeline.prepare(history))), tools=effective_tools)

    request()
    for i, (tool, rc) in enumerate((("view_xlsx", 0), ("bash", 1), ("bash", 0), ("bash", 0), ("bash", 0))):
        cid = str(i)
        action = dict(
            role="assistant",
            content="",
            tool_calls=[dict(id=cid, type="function", function=dict(name=tool, arguments="{}"))],
            extra=dict(actions=[dict(tool_call_id=cid)]),
        )
        text = "error" if rc else "done"
        history.append(action)
        history.extend(render_observations(templates, action, [dict(output=text, returncode=rc)]))
        request()
        if i == 1:
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])
            try:
                parse_function_call(response, [], templates["format_error_template"])
            except ParseError as error:
                history.append(dict(role="user", content=str(error)))
            request()
            history.pop()  # Continue the separate long-context fixture from the tool history.
    if not pipeline.compactor.covered_steps:
        raise ValueError("Canary fixture did not exercise compaction")
    return runtime.log


def run_canary_check(
    prompts,
    trigger,
    slots=None,
    *,
    tools=None,
    tool_descriptions=None,
    optimize_context_slots=True,
):
    slots = dict(slots or SEED)
    baseline = replay(
        prompts,
        slots,
        trigger,
        tools=tools,
        tool_descriptions=tool_descriptions,
        optimize_context_slots=optimize_context_slots,
    )
    result = {}
    scheduled = {
        "system_role": list(range(1, 8)),
        "task_framing": list(range(1, 8)),
        "tool_error_recovery": [3, 4],
        "format_recovery": [4],
        "turn_state_reminder": {"after_first_bash": [3], "after_first_view_xlsx": [2], "disabled": []}[
            trigger
        ],
    }
    for slot in slots:
        expected = [r["call_index"] for r in baseline if r["slots"][slot]["exposed"]]
        if is_tool_slot(slot):
            tool_name = parse_tool_slot(slot)
            assert tool_name is not None
            changed = replay(
                prompts,
                slots | {slot: f"__GEPA_CANARY_TOOL_{tool_name.upper()}__"},
                trigger,
                tools=tools,
                tool_descriptions=tool_descriptions,
                optimize_context_slots=optimize_context_slots,
            )
            actual = [
                a["call_index"]
                for a, b in zip(baseline, changed, strict=True)
                if a.get("tools_sha256") != b.get("tools_sha256")
            ]
            msg_changed = [
                a["call_index"]
                for a, b in zip(baseline, changed, strict=True)
                if a["messages_sha256"] != b["messages_sha256"]
            ]
            if msg_changed:
                raise ValueError(f"Canary {slot} polluted message channel on calls {msg_changed}")
            if actual != list(range(1, 8)) or actual != expected:
                raise ValueError(f"Canary {slot}: expected {expected}, observed {actual}")
        else:
            changed = replay(
                prompts,
                slots | {slot: f"__GEPA_CANARY_{slot.upper()}__"},
                trigger,
                tools=tools,
                tool_descriptions=tool_descriptions,
                optimize_context_slots=optimize_context_slots,
            )
            actual = [
                a["call_index"]
                for a, b in zip(baseline, changed, strict=True)
                if a["messages_sha256"] != b["messages_sha256"]
            ]
            tools_changed = [
                a["call_index"]
                for a, b in zip(baseline, changed, strict=True)
                if a.get("tools_sha256") != b.get("tools_sha256")
            ]
            if tools_changed:
                raise ValueError(f"Canary {slot} altered tools_sha256 on calls {tools_changed}")
            if (
                actual != scheduled[slot]
                or actual != expected
                or (not actual and not (slot == "turn_state_reminder" and trigger == "disabled"))
            ):
                raise ValueError(f"Canary {slot}: expected {expected}, observed {actual}")
        result[slot] = actual
    return {"changed_calls": result, "exposure_log": baseline}


def baseline_admission(scores, *, smoke=False, required_slots=None):
    eligible = [score for score in scores if score.search_key is not None]
    required = {"system_role", "task_framing"} if required_slots is None else set(required_slots)
    return dict(
        measurable_tasks=len(eligible),
        reminder_exposed_tasks=sum("turn_state_reminder" in s.exposed_slots for s in eligible),
        admitted=smoke
        or any(
            s.model_responded
            and s.exit_status
            and s.delivery != "unknown"
            and required <= set(s.exposed_slots)
            for s in eligible
        ),
    )
