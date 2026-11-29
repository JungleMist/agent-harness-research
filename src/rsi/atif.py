"""Read ATIF trajectories: excerpts and tool failures.

Observation results carry per-result metadata in ``extra`` (``returncode``, ``raw_output``,
``exception_info``, ``timed_out``, ``interrupt_type``, ``role``) when the producer supplies it.
Without that metadata detection falls back to observation text only. Results that a producer
could not attach to an agent step may be supplied in ``extra.unattached_observations``.
"""
import json
from pathlib import Path
import re

_FORMAT_ERROR = re.compile(
    r"(?im)^\s*(?:Your (?:last output (?:did not use any|included multiple) tool calls|"
    r"action could not be parsed properly)|No tool calls found|Error parsing tool call arguments|"
    r"Unknown tool\b|Missing .*argument.*tool call|Tool call arguments are not valid JSON)"
)
_ERROR_LINE = re.compile(
    r"(?im)^\s*(?:Traceback \(most recent call last\):|"
    r"(?:[A-Za-z_]\w*\.)*(?:[A-Za-z_]\w*(?:Error|Exception)|Error|Exception):|"
    r"Error (?:processing|opening|reading|writing|loading|executing)\b|"
    r"(?:fatal|error|failed)(?:\s*:|\s*$)|(?:/[\w/.-]+/)?(?:bash|sh):.+"
    r"(?:command not found|no such file|permission denied|syntax error)|"
    r"The command .+ was cancelled because it took more than)|<(?:tool_)?error(?:\s|>)"
)
_RETURNCODE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>", re.I)
# Observation roles that report tool execution or call-format feedback.
_TOOL_ROLES = {"tool", "function_call_output"}


def load_atif(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise ValueError(f"{path}: not an ATIF trajectory (expected a steps list)")
    return data


def excerpt(atif, max_chars):
    """Keep early decisions and the tail near verification/submission."""
    steps = atif["steps"]
    positions = sorted(set(range(min(3, len(steps)))) | set(range(max(0, len(steps) - 4), len(steps))))
    return [{"index": i, "text": json.dumps(steps[i], ensure_ascii=False)[:max_chars]} for i in positions]


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content
                         if isinstance(part, dict) and isinstance(part.get("text"), str))
    return json.dumps(content, ensure_ascii=False) if content is not None else ""


def _call(call):
    return {"id": call.get("tool_call_id"), "tool": call.get("function_name"), "arguments": call.get("arguments")}


def _failure(result, calls):
    extra = result.get("extra") or {}
    content = _text(result.get("content"))
    raw = _text(extra.get("raw_output")) or content
    call_id = result.get("source_call_id")
    returncode = extra.get("returncode", extra.get("exit_code"))
    if returncode is None and (match := _RETURNCODE.search(content)):
        returncode = int(match[1])
    if isinstance(returncode, str) and re.fullmatch(r"-?\d+", returncode):
        returncode = int(returncode)
    exception = extra.get("exception_info")
    error = extra.get("error")
    if not error and raw.lstrip().startswith("{"):
        try:
            payload = json.loads(raw)
        except ValueError:
            pass
        else:
            if isinstance(payload, dict):
                error = payload.get("error")

    lines = [line.strip() for line in raw.splitlines() if _ERROR_LINE.search(line)]
    if extra.get("interrupt_type") == "FormatError" or _FORMAT_ERROR.search(content):
        kind = "call_format"
    elif extra.get("timed_out") is True or "was cancelled because it took more than" in raw:
        kind = "timeout"
    elif ((type(returncode) is int and returncode != 0) or exception or error or lines
          or extra.get("is_error") is True or extra.get("status") in ("error", "failed")):
        kind = "execution"
    else:
        return None

    if kind == "call_format":
        matching = calls
    elif call_id:
        matching = [call for call in calls if call["id"] == call_id]
    elif len(calls) == 1:
        matching = calls
    else:
        matching = []
    diagnostic = _text(error or exception) or ("\n".join(lines) if lines else raw.strip())
    return {"kind": kind, "tool_call_id": call_id or (matching[0]["id"] if len(matching) == 1 else None),
            "calls": matching, "returncode": returncode, "diagnostic": diagnostic, "observation": raw}


def _observations(atif):
    """Yield (results, calls, location) for every step and for unattached results, in order."""
    unattached = [item for item in (atif.get("extra") or {}).get("unattached_observations") or []
                  if isinstance(item, dict)]
    positions = [(item.get("extra") or {}).get("native_message_index") for item in unattached]
    pending = sorted(zip(positions, range(len(unattached))), key=lambda p: (p[0] is None, p[0] or 0, p[1]))

    def first_index(step):
        indices = [(r.get("extra") or {}).get("native_message_index")
                   for r in (step.get("observation") or {}).get("results") or []]
        return min((i for i in indices if isinstance(i, int)), default=None)

    for index, step in enumerate(atif["steps"]):
        start = first_index(step)
        while pending and pending[0][0] is not None and start is not None and pending[0][0] < start:
            _, n = pending.pop(0)
            yield [unattached[n]], [], {"step_index": None, "step_id": None, "unattached_index": n}
        calls = [_call(call) for call in step.get("tool_calls") or []]
        results = (step.get("observation") or {}).get("results") or []
        yield results, calls, {"step_index": index, "step_id": step.get("step_id")}
    for _, n in pending:
        yield [unattached[n]], [], {"step_index": None, "step_id": None, "unattached_index": n}


def tool_errors(atif, source):
    """Yield one event per failed observation result, with a pointer to its location."""
    for results, calls, location in _observations(atif):
        for n, result in enumerate(results):
            extra = result.get("extra") or {}
            role = extra.get("role")
            # Enriched producers mark plain user feedback; only tool output and format errors count.
            if role is not None and role not in _TOOL_ROLES and extra.get("interrupt_type") != "FormatError":
                continue
            if event := _failure(result, calls):
                yield {**event, "source": source, **location, "observation_index": n}
