"""RSI iteration axis: offline (train/dev/test rounds) and online (paired batch streams) schedules.

Each evolution step turns one finished batch into RSI trajectory records and calls the atomic
RSI methods (``rsi.L1.learn``, then ``rsi.L2.evolve`` for l1_l2). The schedule only passes
the resulting state file to subsequent subject runs.
"""
import asyncio
from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import shutil
import tomllib

import yaml

from rsi import L1, L2, AgentState, LLMFailure, load_l1_result
from rsi.store import read_json, write_json

from agent_research.benchmarks.harbor_environment import load_environment_config, require_single_attempt
from agent_research.optimizations.self_improvement.coach import HarborCoachRunner, ScriptedCoachRunner
from agent_research.optimizations.self_improvement.protocol import paired_delta, select_splits
from agent_research.optimizations.self_improvement.records import records_from_run, validate_observer_subject
from agent_research.optimizations.self_improvement.transport import client_factory, llm_config, scripted_factory


class Evolution:
    """One configured RSI strategy. LLM settings and endpoint capabilities are checked here,
    before any subject task is dispatched.

    ``rsi_model`` optionally supplies the observer and coach model as its own composed profile
    (``load_adapter(agent_config, model_config=...)``). Without it the subject's own model observes
    and coaches; with it the external model does. Either way the corpus is only this cell's own
    trajectories.
    """

    def __init__(self, protocol, adapter, *, smoke, resume=False, rsi_model=None):
        self.adapter, self.smoke, self.resume = adapter, smoke, resume
        self.online = protocol["mechanism"] == "online"
        self.rsi_model, self.external = rsi_model, rsi_model is not None
        rsi = adapter if rsi_model is None else rsi_model
        self.llm = llm_config(rsi, smoke=smoke)
        connect = scripted_factory if smoke else client_factory(rsi)
        self.l1 = L1(self.llm, protocol["observer"], connect, probe=not smoke)
        self.l2 = None
        if protocol["strategy"] == "l1_l2":
            runner = ScriptedCoachRunner() if smoke else HarborCoachRunner(rsi.config["model"])
            self.l2 = L2(self.llm, protocol["coach"], runner, connect, probe=not smoke)

    @property
    def provenance(self):
        """RSI model identity for the run protocol; the API key is never serialized."""
        source = self.adapter if self.rsi_model is None else self.rsi_model
        return {**self.llm.identity(), "external_rsi_model": self.external,
                "model_config": source.config_sources["model"],
                "max_input_tokens": self.llm.max_input_tokens, "max_output_tokens": self.llm.max_output_tokens,
                "request": source.resolve_request_config()}

    async def __call__(self, run, task_root, ids, destination, round_number, previous=None):
        """Return the state file for the next subject runs (``previous`` when the update failed)."""
        checkpoint = destination / "evolution_status.json"
        if self.resume and checkpoint.exists() and read_json(checkpoint)["status"] == "failed_retained_previous":
            return previous
        final = destination / "state.json"
        if self.resume and final.exists():
            return final  # Atomic state writes are completion checkpoints.
        parent = AgentState.load(previous) if previous else None
        # Offline rounds regenerate the whole pack: the prior pack shaped the train trajectories,
        # so it is part of the observed agent, not a merge input. Online updates build on it.
        prior = parent.lesson_pack() if self.online and parent else None
        metadata = {"engineering_smoke": self.smoke, "round": round_number}
        l1_dir = destination / "l1"
        try:
            if self.resume and (l1_dir / "lessons.json").exists():
                l1 = load_l1_result(l1_dir)
            else:
                batch, records = records_from_run(run, task_root, ids, smoke=self.smoke,
                                                  id_prefix=f"r{round_number}:")
                if not self.smoke:
                    validate_observer_subject(batch, self.adapter, self.llm, destination,
                                              external=self.external)
                l1 = await asyncio.to_thread(self.l1.learn, records, l1_dir, prior=prior,
                                             resume=self.resume, metadata=metadata)
        except LLMFailure as error:
            write_json(checkpoint, {"status": "failed_retained_previous", "stage": "l1",
                                    "error_type": type(error).__name__, "error": str(error),
                                    "previous_state": str(previous) if previous else None})
            return previous
        if self.l2 is None:
            AgentState.from_pack(l1.pack, metadata=metadata).save(final)
            write_json(checkpoint, {"status": "completed", "stage": "l1", "l1_status": l1.status})
        else:
            result = await self.l2.evolve(l1, destination / "l2", parent=parent, metadata=metadata)
            result.state.save(final)
            write_json(checkpoint, {"status": "completed", "stage": "l2", "l1_status": l1.status,
                                    "l2_status": result.decision["status"]})
        return final


async def run_offline(dataset, output, config, *, dispatch, evolve, smoke, splits, split_method, rsi_model=None):
    output.mkdir(parents=True, exist_ok=False)
    record = {key: sorted(ids) for key, ids in splits.items()}
    record.update(engineering_smoke=smoke, k=config["rounds"], status="running", split_method=split_method,
                  experiment_config=config, stages={}, effects={},
                  **({"rsi_model": rsi_model} if rsi_model is not None else {}))
    protocol = output / "run_protocol.json"
    write_json(protocol, record)

    async def run_stage(round_number, split, state=None):
        stage = f"r{round_number}_{split}"
        result = await dispatch(dataset, output / stage, splits[split], state)
        record["stages"][stage] = {key: result[key] for key in ("completed", "errors", "reward_metrics")}
        write_json(protocol, record)
        if result["errors"]:
            raise ValueError(f"{stage} had infrastructure errors")
        return result

    try:
        await run_stage(0, "train")
        base_dev = await run_stage(0, "dev")
        states = {}
        for round_number in range(1, config["rounds"] + 1):
            learning = output / f"evolution_round_{round_number}"
            learning.mkdir()
            states[round_number] = await evolve(output / f"r{round_number - 1}_train", dataset, splits["train"],
                                                learning, round_number, states.get(round_number - 1))
            await run_stage(round_number, "train", states[round_number])
            dev = await run_stage(round_number, "dev", states[round_number])
            record["effects"][f"r{round_number}_dev"] = paired_delta(base_dev, dev)
            write_json(protocol, record)
        final = config["test_round"]
        base_test = await run_stage(0, "test")
        test = await run_stage(final, "test", states[final])
        record["effects"][f"r{final}_test"] = paired_delta(base_test, test)
        record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        write_json(protocol, record)


def offline_splits(dataset, config, *, train=None, dev=None, test=None, train_ratio=None):
    """Return (splits, split_method); a train_ratio override is written back into config."""
    ratios = config["split_ratios"]
    explicit = (train, dev, test) if any(v is not None for v in (train, dev, test)) else None
    if train_ratio is not None:
        if explicit is not None or not 0 < train_ratio < 1:
            raise ValueError("--train-ratio must be between 0 and 1 and cannot be combined with explicit IDs")
        remaining = 1 - train_ratio
        ratios = {"train": train_ratio, **{
            key: remaining * ratios[key] / (ratios["dev"] + ratios["test"]) for key in ("dev", "test")}}
        config["split_ratios"] = ratios
    splits = select_splits(dataset, ratios, config["shuffle_seed"], explicit=explicit)
    return splits, "explicit" if explicit else "category_seeded_shuffle"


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


def completed_stream(batch, stream, names):
    checkpoint = batch / f"{stream}_result.json"
    source = checkpoint if checkpoint.exists() else batch / stream / "summary.json"
    if not source.exists():
        raise ValueError(f"Cannot resume partial stream {batch.name}/{stream}: no complete summary; "
                         "existing tasks will not be rerun")
    result = read_json(source)
    rows = result.get("tasks", [])
    if (len(rows) != len(names) or {row["task"] for row in rows} != set(names)
            or result["completed"] + result["errors"] != len(names)
            or any(row.get("status") not in {"completed", "error"} for row in rows)):
        raise ValueError(f"Incomplete stream checkpoint: {source}")
    return result


def resume_record(output, config, *, smoke, rsi_model=None):
    """Read-only preflight, usable to audit an interruption without running models."""
    record = read_json(output / "run_protocol.json")
    original = record["experiment_config"]
    if (record["mechanism"] != "online" or record["engineering_smoke"] is not smoke
            or any(original.get(key) != config.get(key) for key in ("mechanism", "strategy", "online", "shuffle_seed"))):
        raise ValueError("Resume must preserve mechanism, strategy, batch schedule, shuffle seed and smoke mode")

    def identity(model):
        return None if model is None else {key: model[key] for key in ("model", "endpoint_sha256")}
    if identity(record.get("rsi_model")) != identity(rsi_model):
        raise ValueError("Resume must preserve the RSI model")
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


async def run_online(dataset, output, config, *, dispatch, evolve, compare=paired_delta, smoke,
                     environment_config, resume=False, rsi_model=None):
    protocol = output / "run_protocol.json"
    if resume:
        record = resume_record(output, config, smoke=smoke, rsi_model=rsi_model)
        if record["status"] == "completed":
            return
        # Preserve the original protocol and record the intervention change explicitly.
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
        output.mkdir(parents=True, exist_ok=False)
        settings = config["online"]
        tasks = prepare_tasks(dataset, output, environment_config)
        order = task_order(tasks, config["shuffle_seed"], settings["shuffle"])
        size = settings["batch_size"]
        batches = [order[start:start + size] for start in range(0, len(order), size)]
        record = {"mechanism": "online", "strategy": config["strategy"], "engineering_smoke": smoke,
                  "experiment_config": config, "status": "running", "task_order": order,
                  "batch_plan": batches, "source_dataset": str(dataset), "excluded_from_pairing": [],
                  "batches": [], **({"rsi_model": rsi_model} if rsi_model is not None else {})}
    write_json(protocol, record)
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
            write_json(protocol, record)
            results = {}
            for stream in streams:
                if resume and (stream in entry["streams"] or (batch / stream).exists()
                               or (batch / f"{stream}_result.json").exists()):
                    results[stream] = completed_stream(batch, stream, names)
                else:
                    results[stream] = await dispatch(output / "tasks" / stream, batch / stream,
                                                     names, state if stream == "rsi" else None)
                    write_json(batch / f"{stream}_result.json", results[stream])
                entry["streams"][stream] = {key: results[stream][key]
                                            for key in ("completed", "errors", "reward_metrics", "metrics")}
                write_json(protocol, record)
            failed = {stream: sorted(row["task"] for row in result.get("tasks", []) if row["status"] != "completed")
                      for stream, result in results.items()}
            excluded = sorted(set().union(*failed.values()))
            if any(result["errors"] for result in results.values()) and not excluded:
                raise ValueError(f"Online batch {index} reported errors without task records")
            entry["error_tasks"] = failed
            entry["excluded_from_pairing"] = excluded
            record["excluded_from_pairing"] = sorted({*record["excluded_from_pairing"], *excluded})
            entry["effect"] = compare(results["control"], results["rsi"])
            write_json(protocol, record)
            if index < len(batches):
                destination = batch / "evolution"
                destination.mkdir(exist_ok=resume)
                state = await evolve(batch / "rsi", output / "tasks/rsi", set(names), destination, index, state)
                status = destination / "evolution_status.json"
                entry["evolution"] = read_json(status) if status.exists() else {"status": "completed"}
                entry["state_after"] = str(state.relative_to(output)) if state else None
                entry["state_sha256"] = hashlib.sha256(state.read_bytes()).hexdigest() if state else None
            write_json(protocol, record)
        record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(protocol, record)
