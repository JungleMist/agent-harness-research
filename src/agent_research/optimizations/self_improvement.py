"""RSI L1. Learn on the host and inject literal lessons per task."""
import hashlib
import json
import re
import tomllib

from agent_research.common.llm import ChatTransport, count_tokens, resolve_sampling_config, resolve_thinking_config
from agent_research.common.trajectory import summarize_trajectories

from agent_research.optimizations.rsi_schema import MAX_LESSONS, validate_lessons
from agent_research.optimizations.rsi_tool_errors import collect_tool_errors

from agent_research.optimizations.rsi_observer import ObserverRequests, observer_options

MAX_EXCERPTS = 8


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def category(task):
    return tomllib.loads((task / "task.toml").read_text()).get("metadata", {}).get("category")


def apply_lessons(config, task, path, *, smoke):
    raw = path.read_bytes()
    return apply_lesson_data(config, task, json.loads(raw), smoke=smoke, raw=raw)


def apply_lesson_data(config, task, pack, *, smoke, raw=None):
    if raw is None:
        raw = json.dumps(pack, sort_keys=True).encode()
    if pack.get("schema_version") != 1 or pack.get("engineering_smoke") is not smoke:
        raise ValueError("Incompatible L1 lesson pack")
    lessons = validate_lessons(pack["lessons"], pack["evidence_categories"], max_lessons=pack.get("max_lessons", MAX_LESSONS))
    route = category(task)
    selected = [(i, item) for i, item in enumerate(lessons, 1)
                if item["category"] in (None, route)]
    if selected:
        lines = []
        for _, item in selected:
            condition = re.sub(r"^(?:when\s+)+", "", item["condition"].strip(), flags=re.IGNORECASE)
            lines.append(f"- When {condition}: {item['action']}")
        literal = "\n\nPrior experience (apply only when relevant):\n" + "\n".join(lines)
        template = config["agent"]["system_template"] + literal.replace("{", "{{ '{' }}")
        config["agent"]["system_template"] = template
        if "prompts" in config:
            config["prompts"]["system_template"] = template
    return {"l1_lessons": {"sha256": hashlib.sha256(raw).hexdigest(),
                           "round": pack.get("round"), "ids": [f"L1-{i:02}" for i, _ in selected]}}


def collect_evidence(run, dataset, train, *, smoke, max_excerpts=MAX_EXCERPTS, max_excerpt_chars=900, evidence_prefix=""):
    batch = read_json(run / "batch_config.json")
    if (batch["engineering_smoke"] is not smoke
            or set(batch["task_paths"]) != {str(dataset / name) for name in train}):
        raise ValueError("Corpus does not match the selected train split")
    index = summarize_trajectories(run)
    if {item["task"] for item in index["tasks"]} != set(train):
        raise ValueError("Unexpected task IDs in train export")
    candidates, signals, tool_errors = [], [], []
    for item in index["tasks"]:
        task = item["task"]
        exported = run / "trajectories" / item["file"]
        record = read_json(exported)
        status = record.get("status") or {}
        for n, attempt in enumerate(record["attempts"], 1):
            rewards = attempt.get("rewards") or {}
            reward = rewards.get("reward")
            model_failure = (status.get("model_failure") in {"RepeatedFormatError", "AgentTimeoutError"}
                             and status.get("trial") == attempt["trial"])
            if model_failure:
                reward = status["rewards"]["reward"]
            outcome = ("infrastructure_error" if (attempt["exception_info"] and not model_failure) or status.get("status") == "error"
                       else "passed" if reward == 1 else "failed" if reward == 0 else "unscored")
            signal = {"id": f"{evidence_prefix}{task}:{n}", "task": task, "category": category(dataset / task),
                      "outcome": outcome, "reward": reward,
                      "reward_source": "model_failure" if model_failure else "verifier",
                      "model_failure": status.get("model_failure") if model_failure else None, "source": attempt["source_trajectory"],
                      "issues": attempt["issues"] + record["issues"]}
            signals.append(signal)
            for index, error in enumerate(collect_tool_errors(run, attempt), 1):
                tool_errors.append({**signal, **error, "attempt_id": signal["id"],
                                    "id": f"{signal['id']}:tool-error:{index}"})
            trajectory = attempt["trajectory"]
            if trajectory is None or outcome not in {"passed", "failed"}:
                continue
            steps = trajectory.get("steps", trajectory.get("messages", []))
            # Retain early decisions and the tail near verification/submission.
            positions = sorted(set(range(min(3, len(steps)))) | set(range(max(0, len(steps)-4), len(steps))))
            if positions:
                candidates.append({**signal, "excerpt": [
                    {"index": i, "text": json.dumps(steps[i], ensure_ascii=False)[:max_excerpt_chars]}
                    for i in positions]})
    # One exemplar per outcome/category before adding redundant examples.
    unique, rest, seen = [], [], set()
    for item in candidates:
        key = item["outcome"], item["category"]
        (rest if key in seen else unique).append(item)
        seen.add(key)
    return batch, signals, (unique + rest)[:max_excerpts], tool_errors


def select_tool_errors(tool_errors, limit, max_chars):
    """Give distinct failures the first slots and keep full observations in the corpus."""
    unique, repeated, seen = [], [], set()
    for error in tool_errors:
        if error["outcome"] == "infrastructure_error":
            continue
        tools = tuple(call["tool"] for call in error["calls"])
        signature = error["kind"], error["category"], tools, error["diagnostic"]
        (repeated if signature in seen else unique).append(error)
        seen.add(signature)

    selected = []
    for error in (unique + repeated)[:limit]:
        entry = {key: error[key] for key in ("id", "category", "kind", "reward", "outcome", "returncode")}
        diagnostic = error["diagnostic"]
        entry["diagnostic"] = diagnostic[-max_chars:]
        arguments = [{"tool": call["tool"], "arguments": call["arguments"]} for call in error["calls"]]
        entry["calls"] = json.dumps(arguments, ensure_ascii=False)[:max_chars]
        selected.append(entry)
    return selected


def validate_observer_subject(batch, adapter, resolved, output):
    """Validate execution identities; file paths/hashes are provenance, never run locks."""
    if batch["model"] != resolved["name"]:
        raise ValueError(f"Observer model {resolved['name']!r} does not match source batch {batch['model']!r}")
    if batch["composition"]["harness"] != adapter.manifest.name:
        raise ValueError("Observer harness does not match source batch")
    write_json(output / "observer_provenance.json", {
        "model": resolved["name"], "harness": adapter.manifest.name,
        "source_config_sources": batch.get("config_sources", {}),
        "observer_config_sources": adapter.config_sources,
        "source_metadata_changed": batch.get("config_sources", {}) != adapter.config_sources,
    })


def learn(run, dataset, train, output, adapter, *, smoke, round_number, observer, previous_pack=None, resume=False):
    max_lessons = observer["max_lessons"]
    observer = observer_options(observer)
    max_refs = observer["max_evidence_ids_per_lesson"]
    if resume and (output / "corpus.json").exists():
        corpus = read_json(output / "corpus.json")
        batch = read_json(run / "batch_config.json")
        signals, excerpts = corpus["signals"], corpus["selected"]
        tool_errors = corpus.get("tool_errors", [])
        selected_errors = corpus.get("selected_tool_errors", [])
        evidence = [*selected_errors, *excerpts]
    else:
        batch, signals, excerpts, tool_errors = collect_evidence(
            run, dataset, train, smoke=smoke, max_excerpts=observer["max_excerpts"],
            max_excerpt_chars=observer["max_excerpt_chars"], evidence_prefix=f"r{round_number}:")
        # Reserve part of the existing observer budget for tool failures and fill unused
        # slots from either source. A one-slot budget favors the explicit tool error.
        maximum = observer["max_excerpts"]
        error_budget = max((maximum + 1) // 2, maximum - len(excerpts))
        selected_errors = select_tool_errors(tool_errors, error_budget, observer["max_excerpt_chars"])
        excerpts = excerpts[:maximum - len(selected_errors)]
        evidence = [*selected_errors, *excerpts]
        write_json(output / "corpus.json", {"batch_sha256": hashlib.sha256(
            (run / "batch_config.json").read_bytes()).hexdigest(), "signals": signals, "selected": excerpts,
            "tool_errors": tool_errors, "selected_tool_errors": selected_errors})
    if not evidence and not any(item.get("model_failure") for item in signals):
        raise ValueError("No scored train excerpts or learnable tool errors available for L1")
    categories = {item["id"]: item["category"] for item in evidence}
    prior = []
    if previous_pack is not None:
        previous = read_json(previous_pack)
        prior = validate_lessons(previous["lessons"], previous["evidence_categories"],
                                 max_lessons=max_lessons)
        for lesson in prior:
            for ref in lesson["evidence_ids"]:
                categories[ref] = previous["evidence_categories"][ref]
    if not evidence:
        lessons = prior
        write_json(output / "observations.json", {"status": "skipped_no_evidence", "calls": []})
    elif smoke:
        lessons = [{"condition": "editing a workbook", "action": "check the target sheet before writing",
                    "category": None, "evidence_ids": [evidence[0]["id"]]}]
        if "self_consistency" in observer:
            from agent_research.optimizations.rsi_consistency import select_lessons
            def scripted_client(path, settings, seconds):
                write_json(path, {"scripted": True, "calls": []})
            scripted_lessons = lessons
            lessons = select_lessons(output, observer, {"engineering_smoke": True}, evidence, prior,
                                     categories, scripted_client, lambda _: scripted_lessons)
        else:
            write_json(output / "observations.json", {"scripted": True, "calls": []})
    else:
        resolved = adapter.resolve_model_config()
        validate_observer_subject(batch, adapter, resolved, output)
        request = adapter.resolve_request_config()
        sampling = resolve_sampling_config(adapter.config["model"])
        if "temperature" in observer:
            sampling["temperature"] = observer["temperature"]
        def requests(path, settings, seconds, *, judge=False):
            kwargs = dict(sampling)
            if judge:
                kwargs.update(temperature=0, top_p=1)
            transport = ChatTransport(model_name=resolved["name"], api_key=resolved["api_key"],
                model_kwargs={"api_base": resolved["base_url"], "timeout": request["request_timeout"],
                              "num_retries": 0, **kwargs,
                              **resolve_thinking_config({"thinking": False if judge else settings["thinking"]})},
                retry_config=request["retry"], wall_time_limit=seconds)
            return ObserverRequests(path, transport, options=settings, model=resolved["name"],
                                    count_tokens=count_tokens, write_json=write_json, resume=resume)
        limit = observer["context_tokens"]
        observer = dict(observer, context_tokens=min(limit, adapter.config["model"].get("max_input_tokens") or limit))
        def generate(client):
            return generate_lessons(client, evidence, categories, prior, max_lessons, max_refs, selected_errors)
        if "self_consistency" in observer:
            from agent_research.optimizations.rsi_consistency import select_lessons
            from agent_research.optimizations.rsi_selection import digest
            identity = {"model": resolved["name"], "endpoint_sha256": digest(resolved["base_url"]), "sampling": sampling}
            lessons = select_lessons(output, observer, identity, evidence, prior, categories, requests, generate)
        else:
            client = requests(output / "observations.json", observer, observer["wall_seconds"])
            lessons = generate(client)
    validate_lessons(lessons, categories, max_lessons=max_lessons)
    pack = output / "lessons.json"
    write_json(pack, {"schema_version": 1, "engineering_smoke": smoke, "round": round_number, "max_lessons": max_lessons,
                      "evidence_categories": categories, "lessons": lessons,
                      "previous_pack": str(previous_pack) if previous_pack else None})
    return pack


def generate_lessons(requests, evidence, categories, prior, max_lessons, max_refs, selected_errors):
    def object_schema(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    def validate_observation(value):
        if (not isinstance(value, dict) or set(value) != {"observation"} or
                not isinstance(value["observation"], str) or len(value["observation"]) > 400):
            raise ValueError("Expected one observation string of up to 400 characters")

    def validate_synthesis(value):
        if not isinstance(value, dict) or set(value) != {"lessons"}:
            raise ValueError('Expected {"lessons": [...]} with no other fields')
        validate_lessons(value["lessons"], categories, max_lessons=max_lessons)
        if any(len(lesson["evidence_ids"]) > max_refs for lesson in value["lessons"]):
            raise ValueError(f"At most {max_refs} evidence IDs per lesson")

    observations = []
    for item in evidence:
        tool_error = "kind" in item
        instruction = ("Identify any actionable tool call mistake and how to prevent or recover from it. "
                       "Use the diagnostic and arguments. A tool error can occur even if the task passed. "
                       "If the status is expected or evidence is insufficient, say so."
                       if tool_error else
                       "Describe one observed behavior and its plausible relationship to the verifier outcome.")
        observation = requests.ask(instruction + " Return one observation string of at most 400 characters.",
                          item, object_schema({"observation": {"type": "string", "maxLength": 400}}),
                          stage="observation", validate=validate_observation)
        observations.append({"id": item["id"], "category": item["category"], **observation})
        if tool_error:
            observations[-1]["kind"] = item["kind"]
    rule_schema = object_schema({
        "condition": {"type": "string", "maxLength": 240},
        "action": {"type": "string", "maxLength": 240},
        "category": {"enum": [None, *sorted({v for v in categories.values() if v is not None})]},
        "evidence_ids": {"type": "array", "minItems": 1, "maxItems": min(max_refs, len(categories)),
                         "items": {"enum": list(categories)}},
    })
    tool_lessons = (
        "For observed tool-call problems, create at least one lesson when the evidence supports an actionable fix. "
        "Cite the corresponding tool-error ID. State when the fix applies and the concrete corrected call, "
        "argument convention, or recovery action. Consolidate repeated causes and avoid guessing APIs. "
        if selected_errors else ""
    )
    result = requests.ask(f"{tool_lessons}Return a JSON object with a lessons array of up to {max_lessons} reusable rules. Each rule must have "
                  "condition and action strings (at most 240 characters each), category (null for global), "
                  f"and evidence_ids (at most {max_refs} cited IDs). Avoid workbook-specific values and submission markers. "
                  'Use {"lessons": []} if evidence is insufficient. Preserve useful prior lessons within budget.',
                 {"previous_lessons": prior, "observations": observations},
                 object_schema({"lessons": {"type": "array", "maxItems": max_lessons,
                                            "items": rule_schema}}), stage="synthesis", validate=validate_synthesis)
    return result["lessons"]
