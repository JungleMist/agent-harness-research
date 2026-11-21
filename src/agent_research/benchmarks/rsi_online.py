"""Online RSI schedule, independent of the evolution strategy."""
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import random
import shutil
import tomllib

import yaml

from agent_research.benchmarks.harbor_environment import load_environment_config, require_single_attempt


def task_order(tasks, seed, shuffle):
    if not shuffle:
        return sorted(tasks)
    groups = defaultdict(list)
    for name, source in sorted(tasks.items()):
        category = tomllib.loads((source / "task.toml").read_text()).get("metadata", {}).get("category", "")
        groups[category].append(name)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    queues = []
    for key in keys:
        rng.shuffle(groups[key])
        queues.append(deque(groups[key]))
    order = []
    active = deque(queues)
    while active:
        queue = active.popleft()
        order.append(queue.popleft())
        if queue:
            active.append(queue)
    return order


def validate_task(source):
    """Accept the local, read-only SpreadsheetBench bind layout."""
    if source.is_symlink() or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError(f"Online task copies cannot contain symlinks: {source}")
    task = tomllib.loads((source / "task.toml").read_text())
    environment = task.get("environment", {})
    fields = {"docker_image", "build_timeout_sec", "cpus", "memory_mb", "storage_mb", "workdir"}
    if not environment.get("docker_image") or set(environment) - fields:
        raise ValueError(f"Online task requires a prebuilt image and isolated environment: {source}")
    for section in ("agent", "verifier"):
        if set(task.get(section, {})) - {"timeout_sec"}:
            raise ValueError(f"Unsupported {section} settings in online task: {source}")
    env_dir = source / "environment"
    compose = yaml.safe_load((env_dir / "docker-compose.yaml").read_text())
    if (not isinstance(compose, dict) or set(compose) != {"services"}
            or not isinstance(compose["services"], dict) or set(compose["services"]) != {"main"}):
        raise ValueError(f"Online task requires a single local Compose service: {source}")
    main = compose["services"]["main"]
    if not isinstance(main, dict) or set(main) - {"pull_policy", "volumes", "network_mode"}:
        raise ValueError(f"Unsupported Compose settings in online task: {source}")
    if main.get("network_mode") not in (None, "none"):
        raise ValueError(f"Unsupported online task network mode: {source}")
    for mount in main.get("volumes", []):
        if (not isinstance(mount, dict) or mount.get("type") != "bind"
                or mount.get("read_only") is not True or set(mount) - {"type", "source", "target", "read_only", "bind"}):
            raise ValueError(f"Online task mounts must be read-only binds: {source}")
        path = Path(mount["source"])
        if (path.is_absolute() or "$" in str(path)
                or not (env_dir / path).resolve().is_relative_to(env_dir.resolve())
                or not (env_dir / path).is_file()):
            raise ValueError(f"Online task bind must reference a local copied file: {source}")


def prepare_tasks(dataset, output, environment_config):
    config, _ = load_environment_config(environment_config)
    require_single_attempt(config)
    env = config["environment"]
    if (env.get("type", "docker") != "docker"
            or any(env.get(key) for key in ("mounts", "extra_docker_compose", "kwargs", "import_path", "force_build"))
            or config.get("retry", {}).get("max_retries", 0)):
        raise ValueError("Online RSI requires Docker without external mounts, Compose overrides, or trial retries")
    tasks = {path.name: path for path in sorted(dataset.iterdir())
             if path.is_dir() and (path / "task.toml").is_file()}
    if not tasks:
        raise ValueError("No Harbor tasks found for online RSI")
    for source in tasks.values():
        validate_task(source)
    for name, source in tasks.items():
        snapshot = output / "tasks/rsi" / name
        shutil.copytree(source, snapshot)
        shutil.copytree(snapshot, output / "tasks/control" / name)
    return tasks


def write_record(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def read_record(path):
    return json.loads(path.read_text())


def completed_stream(batch, stream, names):
    checkpoint = batch / f"{stream}_result.json"
    source = checkpoint if checkpoint.exists() else batch / stream / "summary.json"
    if not source.exists():
        raise ValueError(f"Cannot resume partial stream {batch.name}/{stream}: no complete summary; existing tasks will not be rerun")
    result = read_record(source)
    rows = result.get("tasks", [])
    if (len(rows) != len(names) or {row["task"] for row in rows} != set(names)
            or result["completed"] + result["errors"] != len(names)
            or any(row.get("status") not in {"completed", "error"} for row in rows)):
        raise ValueError(f"Incomplete stream checkpoint: {source}")
    return result


def resume_record(output, config, *, smoke):
    """Read-only preflight, usable to audit a legacy interruption without running models."""
    record = read_record(output / "run_protocol.json")
    original = record["experiment_config"]
    if (record["mechanism"] != "online" or record["engineering_smoke"] is not smoke
            or any(original.get(key) != config.get(key) for key in ("mechanism", "strategy", "online", "shuffle_seed"))):
        raise ValueError("Resume must preserve mechanism, strategy, batch schedule, shuffle seed and smoke mode")
    plan = record["batch_plan"]
    if [name for names in plan for name in names] != record["task_order"]:
        raise ValueError("Invalid saved online batch plan")
    for stream in ("control", "rsi"):
        for name in record["task_order"]:
            if not (output / "tasks" / stream / name / "task.toml").is_file():
                raise ValueError(f"Missing saved task: {stream}/{name}")
    for index, entry in enumerate(record["batches"], 1):
        if entry["batch"] != index or entry["task_ids"] != plan[index - 1]:
            raise ValueError("Invalid saved batch checkpoint order")
        batch = output / "batches" / f"{index:04d}"
        for stream in ("control", "rsi"):
            if stream in entry["streams"] or (batch / stream).exists():
                completed_stream(batch, stream, plan[index - 1])
        if entry.get("state_after") and not (output / entry["state_after"]).is_file():
            raise ValueError("Missing completed evolution state")
    return record


async def run_online(dataset, output, config, *, dispatch, evolve, compare, smoke, environment_config, resume=False):
    protocol = output / "run_protocol.json"
    if resume:
        record = resume_record(output, config, smoke=smoke)
        if record["status"] == "completed":
            return
        # Preserve the original protocol and record the intervention change explicitly.
        from datetime import datetime, timezone
        history = record.setdefault("resumptions", [])
        history.append({"at": datetime.now(timezone.utc).isoformat(), "previous_status": record["status"],
                        "previous_error": record.get("error"), "effective_experiment_config": config})
        backup = output / f"run_protocol.before_resume_{len(history):04d}.json"
        if backup.exists():
            raise ValueError(f"Resume backup already exists: {backup}")
        backup.write_bytes(protocol.read_bytes())
        batches = record["batch_plan"]
        record["status"] = "running"
        record.pop("error", None)
        record.pop("error_type", None)
    else:
        settings = config["online"]
        tasks = prepare_tasks(dataset, output, environment_config)
        order = task_order(tasks, config["shuffle_seed"], settings["shuffle"])
        size = settings["batch_size"]
        batches = [order[start:start + size] for start in range(0, len(order), size)]
        record = {"mechanism": "online", "strategy": config["strategy"], "engineering_smoke": smoke,
                  "experiment_config": config, "status": "running", "task_order": order,
                  "batch_plan": batches, "source_dataset": str(dataset), "excluded_from_pairing": [],
                  "batches": []}
    write_record(protocol, record)
    state = None
    cumulative = 0
    try:
        for index, names in enumerate(batches, 1):
            batch = output / "batches" / f"{index:04d}"
            batch.mkdir(parents=True, exist_ok=resume)
            streams = ("control", "rsi") if index % 2 else ("rsi", "control")
            cumulative += len(names)
            if index <= len(record["batches"]):
                entry = record["batches"][index - 1]
                if "state_after" in entry:
                    state = output / entry["state_after"] if entry["state_after"] else None
                    continue
            else:
                entry = {"batch": index, "task_ids": names, "cumulative_tasks": cumulative,
                         "stream_order": list(streams), "streams": {},
                         "state_before": str(state.relative_to(output)) if state else None}
                record["batches"].append(entry)
            write_record(protocol, record)
            results = {}
            for stream in streams:
                if resume and (stream in entry["streams"] or (batch / stream).exists()
                               or (batch / f"{stream}_result.json").exists()):
                    results[stream] = completed_stream(batch, stream, names)
                else:
                    results[stream] = await dispatch(output / "tasks" / stream, batch / stream,
                                                     names, state if stream == "rsi" else None)
                    write_record(batch / f"{stream}_result.json", results[stream])
                entry["streams"][stream] = {key: results[stream][key]
                                             for key in ("completed", "errors", "reward_metrics", "metrics")}
                write_record(protocol, record)
            failed = {stream: sorted(row["task"] for row in result.get("tasks", []) if row["status"] != "completed")
                      for stream, result in results.items()}
            excluded = sorted(set().union(*failed.values()))
            if any(result["errors"] for result in results.values()) and not excluded:
                raise ValueError(f"Online batch {index} reported errors without task records")
            entry["error_tasks"] = failed
            entry["excluded_from_pairing"] = excluded
            record["excluded_from_pairing"] = sorted({*record["excluded_from_pairing"], *excluded})
            entry["effect"] = compare(results["control"], results["rsi"])
            write_record(protocol, record)
            if index < len(batches):
                destination = batch / "evolution"
                destination.mkdir(exist_ok=resume)
                state = await evolve(batch / "rsi", output / "tasks/rsi", set(names), destination, index, state)
                status = destination / "evolution_status.json"
                entry["evolution"] = read_record(status) if status.exists() else {"status": "completed"}
                entry["state_after"] = str(state.relative_to(output)) if state else None
                entry["state_sha256"] = hashlib.sha256(state.read_bytes()).hexdigest() if state else None
            write_record(protocol, record)
        record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_record(protocol, record)
