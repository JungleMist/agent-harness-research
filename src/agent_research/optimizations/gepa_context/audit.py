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

from .injection import GepaContextRuntime
from .manifest import SEED


def replay(prompts, slots, trigger):
    runtime = GepaContextRuntime({"slots": slots, "trigger": trigger})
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
        runtime.audit(api_messages(runtime.outbound(pipeline.prepare(history))))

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


def run_canary_check(prompts, trigger, slots=None):
    slots = dict(slots or SEED)
    baseline = replay(prompts, slots, trigger)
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
        changed = replay(prompts, slots | {slot: f"__GEPA_CANARY_{slot.upper()}__"}, trigger)
        expected = [r["call_index"] for r in baseline if r["slots"][slot]["exposed"]]
        actual = [
            a["call_index"]
            for a, b in zip(baseline, changed, strict=True)
            if a["messages_sha256"] != b["messages_sha256"]
        ]
        if (
            actual != scheduled[slot]
            or actual != expected
            or (not actual and not (slot == "turn_state_reminder" and trigger == "disabled"))
        ):
            raise ValueError(f"Canary {slot}: expected {expected}, observed {actual}")
        result[slot] = actual
    return {"changed_calls": result, "exposure_log": baseline}


def baseline_admission(scores, *, smoke=False):
    eligible = [score for score in scores if score.search_key is not None]
    return dict(
        measurable_tasks=len(eligible),
        reminder_exposed_tasks=sum("turn_state_reminder" in s.exposed_slots for s in eligible),
        admitted=smoke
        or any(
            s.model_responded
            and s.exit_status
            and s.delivery != "unknown"
            and {"system_role", "task_framing"} <= set(s.exposed_slots)
            for s in eligible
        ),
    )
