"""Find tool failures in saved native chat and ATIF trajectories."""
import json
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


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content
                         if isinstance(part, dict) and isinstance(part.get("text"), str))
    return json.dumps(content, ensure_ascii=False) if content is not None else ""


def _call(call):
    function = call.get("function") or call
    return {"id": call.get("tool_call_id") or call.get("call_id") or call.get("id"),
            "tool": function.get("function_name") or function.get("name"),
            "arguments": function.get("arguments")}


def _failure(result, calls, call_id, *, format_error=False):
    extra = result.get("extra") or {}
    content = _text(result.get("content", result.get("output")))
    raw = _text(extra.get("raw_output")) or content
    returncode = extra.get("returncode", result.get("returncode"))
    if returncode is None:
        returncode = extra.get("exit_code", result.get("exit_code"))
    if returncode is None and (match := _RETURNCODE.search(content)):
        returncode = int(match[1])
    if isinstance(returncode, str) and re.fullmatch(r"-?\d+", returncode):
        returncode = int(returncode)

    exception = extra.get("exception_info") or result.get("exception_info")
    error = extra.get("error") or result.get("error")
    if isinstance(result.get("content"), dict):
        error = error or result["content"].get("error")
    elif raw.lstrip().startswith("{"):
        try:
            payload = json.loads(raw)
        except ValueError:
            pass
        else:
            if isinstance(payload, dict):
                error = error or payload.get("error")

    lines = [line.strip() for line in raw.splitlines() if _ERROR_LINE.search(line)]
    if format_error or _FORMAT_ERROR.search(content):
        kind = "call_format"
    elif (extra.get("timed_out") is True or result.get("timed_out") is True
          or "was cancelled because it took more than" in raw):
        kind = "timeout"
    elif (type(returncode) is int and returncode != 0) or exception or error or lines or any(
        data.get("is_error") is True or data.get("status") in ("error", "failed")
        for data in (result, extra)
    ):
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
            "calls": matching, "returncode": returncode, "diagnostic": diagnostic,
            "observation": raw}


def collect_tool_errors(run, attempt):
    """Use native metadata when present and retain a source pointer for every event."""
    trajectory = attempt["trajectory"]
    if trajectory is None:
        return
    source = attempt["source_trajectory"]
    trial = run / attempt["source_trial"]
    if "steps" in trajectory:
        for directory in (trial / "agent", trial):
            for path in sorted(directory.glob("*.trajectory.json")):
                try:
                    native = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                messages = native.get("messages") if isinstance(native, dict) else None
                if isinstance(messages, list) and messages:
                    yield from _chat_errors(messages, path.relative_to(run).as_posix())
                    return
        for index, step in enumerate(trajectory["steps"]):
            calls = [_call(call) for call in step.get("tool_calls") or []]
            observation = step.get("observation") or {}
            observations = observation.get("results") or []
            for n, result in enumerate(observations):
                if event := _failure(result, calls, result.get("source_call_id")):
                    yield {**event, "source": source, "step_index": index,
                           "step_id": step.get("step_id"), "observation_index": n}
    else:
        yield from _chat_errors(trajectory["messages"], source)


def _chat_errors(messages, source):
    calls = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant" or message.get("object") == "response":
            raw_calls = message.get("tool_calls") or [
                item for item in message.get("output") or []
                if isinstance(item, dict) and item.get("type") == "function_call"
            ]
            calls = [_call(call) for call in raw_calls]
            continue
        format_error = (role == "user"
                        and (message.get("extra") or {}).get("interrupt_type") == "FormatError")
        if format_error or role == "tool" or message.get("type") == "function_call_output":
            call_id = message.get("tool_call_id") or message.get("call_id")
            if event := _failure(message, calls, call_id, format_error=format_error):
                yield {**event, "source": source, "message_index": index}
