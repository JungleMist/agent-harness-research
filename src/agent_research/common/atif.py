"""Restore native observation metadata that Harbor's chat-to-ATIF converter drops.

``convert_mini_swe_agent_to_atif`` keeps only observation text. Consumers such as RSI need
the execution metadata (return code, raw output, exceptions, timeouts, format interrupts)
and the originating tool call ID, so this module copies them into ``ObservationResult.extra``
and ``source_call_id``. Alignment replays the converter's routing; on any mismatch nothing is
changed and the reason is recorded in ``atif.extra``. Observations the converter drops because
no agent step precedes them (for example a format error on the first model turn) are kept as
``atif.extra.unattached_observations`` in ObservationResult shape.
"""

# Message fields copied into ObservationResult.extra when present (extra first, then top level).
_FIELDS = ("returncode", "exit_code", "raw_output", "exception_info", "timed_out", "interrupt_type",
           "error", "is_error", "status")
MARKER = "observation_metadata"


def _observation_messages(messages):
    """Yield (attached, index, message, role) in the converter's observation order."""
    last_is_agent = False
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "system" or (role == "user" and index == 1):
            last_is_agent = False
        elif role in ("user", "tool") or message.get("type") == "function_call_output":
            yield last_is_agent, index, message, role or "function_call_output"
        elif role == "assistant" or message.get("object") == "response":
            last_is_agent = True


def _metadata(index, message, role):
    native = message.get("extra") or {}
    metadata = {"role": role, "native_message_index": index}
    for field in _FIELDS:
        if field in native:
            metadata[field] = native[field]
        elif field in message:
            metadata[field] = message[field]
    return metadata


def enrich_observations(atif, messages):
    """Mutate an ATIF dict in place. Return True when every observation result was aligned."""
    results = [result for step in atif.get("steps", []) if step.get("source") == "agent"
               for result in ((step.get("observation") or {}).get("results") or [])]
    observed = list(_observation_messages(messages))
    sources = [item[1:] for item in observed if item[0]]
    extra = atif.setdefault("extra", None) or {}
    if len(results) != len(sources):
        atif["extra"] = {**extra, MARKER: {"status": "unaligned", "results": len(results),
                                           "native_observations": len(sources)}}
        return False
    for result, (index, message, role) in zip(results, sources):
        result["extra"] = {**(result.get("extra") or {}), **_metadata(index, message, role)}
        call_id = message.get("tool_call_id") or message.get("call_id")
        if result.get("source_call_id") is None and call_id:
            result["source_call_id"] = call_id
    unattached = [{"source_call_id": message.get("tool_call_id") or message.get("call_id"),
                   "content": message.get("content", message.get("output")),
                   "extra": _metadata(index, message, role)}
                  for attached, index, message, role in observed if not attached]
    if unattached:
        extra = {**extra, "unattached_observations": unattached}
    atif["extra"] = {**extra, MARKER: {"status": "enriched", "results": len(results),
                                       "unattached": len(unattached)}}
    return True
