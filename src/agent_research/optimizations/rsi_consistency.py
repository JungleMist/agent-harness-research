"""Independent observation-to-pack trajectories over one immutable evidence set."""
import time

from agent_research.optimizations.rsi_observer import ObserverFailure
from agent_research.optimizations.rsi_selection import digest
from agent_research.optimizations.self_improvement import read_json, write_json


def select_lessons(output, settings, identity, evidence, prior, categories, requests, generate):
    root = output / "l1_candidates"
    root.mkdir(exist_ok=True)
    plan = {"settings": settings, "identity": identity, "input_sha256": digest([evidence, prior, categories])}
    plan_path = root / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Unfinished L1 candidate settings or inputs changed")
    write_json(plan_path, plan)
    options = settings["self_consistency"]
    # Charge recorded work from previous sessions while excluding offline downtime.
    spent = sum(call.get("elapsed_seconds", 0) for path in root.glob("*/observations.json")
                for call in read_json(path)["calls"])
    judge_path = root / "judge.json"
    if judge_path.exists():
        spent += sum(call.get("elapsed_seconds", 0) for call in read_json(judge_path)["calls"])
    deadline = time.monotonic() + settings["wall_seconds"] - spent
    groups, results = {}, {}
    for index in range(1, options["n"] + 1):
        folder = root / f"{index:03d}"
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "result.json"
        if checkpoint.exists():
            result = read_json(checkpoint)
        else:
            path = folder / "observations.json"
            elapsed = sum(c.get("elapsed_seconds", 0) for c in read_json(path)["calls"]) if path.exists() else 0
            remaining = min(options["candidate_wall_seconds"] - elapsed, deadline - time.monotonic())
            try:
                if remaining <= 0:
                    raise ObserverFailure("L1 wall time exhausted")
                lessons = generate(requests(path, settings, remaining))
                result = {"status": "valid", "lessons": lessons}
            except ObserverFailure as error:
                result = {"status": "failed", "error": str(error)}
            write_json(checkpoint, result)
        results[folder.name] = result["status"]
        if result["status"] == "valid":
            group = groups.setdefault(digest(result["lessons"]), {"lessons": result["lessons"], "members": []})
            group["members"].append(folder.name)
    decision = {"candidates": results, "groups": {k: v["members"] for k, v in groups.items()}}
    def save_decision():
        logs = list(root.glob("*/observations.json"))
        if judge_path.exists():
            logs.append(judge_path)
        calls = [c for path in logs for c in read_json(path)["calls"]]
        measured = [c["usage"]["total_tokens"] for c in calls if
                    isinstance((c.get("usage") or {}).get("total_tokens"), int)]
        decision.update(structured_calls=len(calls), calls_with_token_usage=len(measured),
                        measured_total_tokens=sum(measured) if measured else None,
                        format_reminders=sum(c["attempt"] > 1 for c in calls),
                        without_thinking_fallbacks=sum(bool(c.get("without_thinking_fallback")) for c in calls))
        write_json(output / "l1_decision.json", decision)

    try:
        if not groups:
            raise ObserverFailure("All L1 trajectories failed")
        if len(groups) == 1:
            winner = next(iter(groups.values()))
            if options["n"] == 1:
                decision["status"] = "single_trajectory"
            else:
                decision["status"] = "agreement" if len(winner["members"]) > 1 else "single_valid"
        else:
            order = sorted(groups, key=lambda key: digest([plan["input_sha256"], key]))
            aliases = {f"option_{i}": groups[key] for i, key in enumerate(order, 1)}
            remaining = deadline - time.monotonic()
            if remaining <= 0 and not judge_path.exists():
                raise ObserverFailure("L1 selection wall time exhausted")
            client = requests(judge_path, settings, max(.001, remaining), judge=True)
            allowed = list(categories)
            schema = {"type": "object", "additionalProperties": False,
                      "required": ["candidate_id", "evidence_ids", "reason"],
                      "properties": {"candidate_id": {"enum": list(aliases)}, "reason": {"type": "string"},
                                     "evidence_ids": {"type": "array", "minItems": 1, "items": {"enum": allowed}}}}
            def validate(obj):
                if not isinstance(obj, dict) or obj.keys() != schema["properties"].keys():
                    raise ValueError("Expected candidate_id, evidence_ids and reason")
                if not isinstance(obj["candidate_id"], str) or obj["candidate_id"] not in aliases:
                    raise ValueError(f"candidate_id must be one of {list(aliases)}")
                refs = obj["evidence_ids"]
                if not isinstance(refs, list) or not refs or any(ref not in allowed for ref in refs):
                    raise ValueError("evidence_ids must cite one or more IDs from the supplied evidence")
                if not isinstance(obj["reason"], str) or not obj["reason"].strip():
                    raise ValueError("reason must be nonempty")
            payload = {"evidence": evidence, "previous_lessons": prior, "candidates": {
                alias: {"lessons": g["lessons"], "independent_samples": len(g["members"])} for alias, g in aliases.items()}}
            selected = client.ask("Choose the original lesson pack best supported by the evidence. Compare semantic "
                "agreement about diagnoses and corrective actions across independent samples. Direct diagnostic "
                "support outranks popularity. Cite supporting IDs and explain your choice briefly.", payload,
                schema, stage="selection", validate=validate)
            winner = aliases[selected["candidate_id"]]
            decision.update(status="selected", selection=selected,
                            aliases={alias: group["members"] for alias, group in aliases.items()})
    except ObserverFailure as error:
        decision.update(status="failed_retained_previous", error=str(error))
        save_decision()
        raise
    representative = winner["members"][0]
    decision["selected_id"] = representative
    save_decision()
    # L2 consumes the observed trajectory supporting the chosen pack.
    write_json(output / "observations.json", read_json(root / representative / "observations.json"))
    return winner["lessons"]
