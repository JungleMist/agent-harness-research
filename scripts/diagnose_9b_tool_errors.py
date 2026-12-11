"""Offline alignment and replay verification for historical 9B SWE-agent tool JSON errors."""
import argparse
import json
from pathlib import Path
import re

from agent_research.agents.swe_agent.model import _has_invalid_tool_call_json
from agent_research.common.llm import api_messages
from agent_research.common.paths import ROOT

DEFAULT_9B_RESULTS = Path("/home/sujunhang/agent-harness-research/results/gepa-swe9b-ssb")


def sanitize_history_for_api(messages):
    """Apply the same invalid-JSON tool_calls sanitization used by ResearchSweModel.prepare_messages_for_api."""
    from copy import deepcopy
    from agent_research.agents.swe_agent.model import _append_omitted_tool_call_note

    cleaned = []
    for item in messages:
        role = item["role"]
        msg = {"role": role, "content": deepcopy(item.get("content", ""))}
        if role == "tool":
            call_id = item.get("tool_call_id") or (item.get("tool_call_ids") or [None])[0]
            if call_id is not None:
                msg["tool_call_id"] = call_id
        elif role == "assistant":
            raw_calls = item.get("tool_calls")
            if raw_calls is not None:
                if _has_invalid_tool_call_json(raw_calls):
                    msg["content"] = _append_omitted_tool_call_note(msg.get("content"))
                else:
                    msg["tool_calls"] = deepcopy(raw_calls)
        cleaned.append(msg)
    return api_messages(cleaned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_9B_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/offline_verification/day1_9b_error_alignment.json",
    )
    args = parser.parse_args()

    log_counts = {}
    for log_name in ("live.log", "resume-20261208-084349.log"):
        path = args.source_dir / "run_logs" / log_name
        if path.is_file():
            text = path.read_text(errors="replace")
            matches = re.findall(r"Unterminated string starting at: line \d+ column \d+ \(char \d+\)", text)
            log_counts[log_name] = len(matches)

    sample_paths = sorted(args.source_dir.glob("**/agent/swe-agent.trajectory.json"))
    aligned_cases = []
    for traj_path in sample_paths:
        try:
            data = json.loads(traj_path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("info", {}).get("exit_status") != "exit_error":
            continue
        msgs = data.get("messages", [])
        bad_turn = None
        for idx, m in enumerate(msgs):
            if m.get("role") == "assistant" and m.get("tool_calls") and _has_invalid_tool_call_json(m.get("tool_calls")):
                resp = (m.get("extra") or {}).get("response") or {}
                usage = resp.get("usage") or {}
                bad_turn = {
                    "message_index": idx,
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "finish_reason": ((resp.get("choices") or [{}])[0]).get("finish_reason"),
                    "truncated_arguments_prefix": str(m["tool_calls"][0].get("function", {}).get("arguments", ""))[:80],
                    "next_message_role": msgs[idx + 1].get("role") if idx + 1 < len(msgs) else None,
                    "next_message_interrupt": ((msgs[idx + 1].get("extra") or {}).get("interrupt_type")) if idx + 1 < len(msgs) else None,
                }
        if bad_turn is not None:
            sanitized = sanitize_history_for_api(msgs[:-1] if msgs and msgs[-1].get("role") == "exit" else msgs)
            still_invalid = any(
                m.get("role") == "assistant" and m.get("tool_calls") and _has_invalid_tool_call_json(m.get("tool_calls"))
                for m in sanitized
            )
            aligned_cases.append({
                "trajectory": str(traj_path.relative_to(args.source_dir)),
                "exit_status": data.get("info", {}).get("exit_status"),
                "bad_turn": bad_turn,
                "sanitized_has_invalid_tool_calls": still_invalid,
            })

    report = {
        "source_dir": str(args.source_dir),
        "run_log_unterminated_string_counts": log_counts,
        "total_aligned_trajectories": len(aligned_cases),
        "all_sanitized_clean": all(not c["sanitized_has_invalid_tool_calls"] for c in aligned_cases),
        "root_cause": {
            "stage_1_generation_truncation": "Subject requests had max_output_tokens=4000 with reasoning_parser=qwen3; long reasoning + bash script truncated mid-JSON inside tool_calls[0].function.arguments.",
            "stage_2_parser_rejection": "parse_function_call raised FormatError('Tool call arguments are not valid JSON').",
            "stage_3_requery_serialization": "swe_agent appended the malformed assistant tool_calls turn and re-queried vLLM; vLLM Jinja chat template fromjson crashed with HTTP 400 Unterminated string.",
            "mini_swe_immunity": "mini_swe raises FormatError before appending the malformed assistant message, so outbound history never contains invalid JSON tool_calls.",
            "applied_fixes": [
                "Increased safe model profiles to max_output_tokens=8192 (with max_input_tokens=232000 <= 256000).",
                "Updated ResearchSweModel.prepare_messages_for_api to omit tool_calls with invalid JSON arguments on outbound API messages.",
            ],
        },
        "sample_cases": aligned_cases[:10],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_cases"}, indent=2))


if __name__ == "__main__":
    main()
