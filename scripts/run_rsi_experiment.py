"""Run RSI with an offline or online schedule and a selected evolution strategy."""
import argparse
import asyncio
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import tomllib

import yaml

from agent_research.agents.registry import load_adapter
from agent_research.benchmarks.harbor_dataset import run_dataset
from agent_research.benchmarks.rsi_online import run_online
from agent_research.common.config import add_config_arguments, DEFAULT_HARBOR_AGENT_CONFIG
from agent_research.common.llm import resolve_sampling_config
from agent_research.common.paths import ROOT
from agent_research.optimizations.self_improvement import category, learn, read_json, write_json
from agent_research.optimizations.rsi_budget import check_budget_capability, normalize_budget
from agent_research.optimizations.rsi_l2 import evolve_l2
from agent_research.optimizations.rsi_observer import ObserverFailure, observer_options

SPLITS = ("train", "dev", "test")
DEFAULT_CONFIG = ROOT / "configs/experiments/rsi_v1.yaml"


def load_protocol(path):
    config = yaml.safe_load(path.read_text())
    required = {"shuffle_seed", "observer"}
    allowed = required | {"split_ratios", "rounds", "test_round", "mechanism", "strategy", "online", "coach"}
    if not isinstance(config, dict) or not required <= set(config) or set(config) - allowed:
        raise ValueError("Invalid RSI experiment configuration fields")
    config.setdefault("mechanism", "offline")
    config.setdefault("strategy", "l1")
    if config["mechanism"] not in ("offline", "online") or config["strategy"] not in ("l1", "l1_l2"):
        raise ValueError("Supported mechanisms: offline, online. Available strategies: l1, l1_l2")
    if type(config["shuffle_seed"]) is not int:
        raise ValueError("shuffle_seed must be an integer")
    if config["mechanism"] == "offline":
        if not {"split_ratios", "rounds", "test_round"} <= set(config):
            raise ValueError("Offline RSI requires split_ratios, rounds and test_round")
        ratios = config["split_ratios"]
        if (not isinstance(ratios, dict) or set(ratios) != set(SPLITS)
                or any(type(v) not in (int, float) or not 0 < v < 1 for v in ratios.values())
                or abs(sum(ratios.values()) - 1) > 1e-9):
            raise ValueError("Train/dev/test ratios must be positive and sum to one")
        for key in ("rounds", "test_round"):
            if type(config[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        if not 1 <= config["test_round"] <= config["rounds"]:
            raise ValueError("Require 1 <= test_round <= rounds")
    else:
        settings = config.get("online")
        if (not isinstance(settings, dict) or set(settings) != {"batch_size", "shuffle"}
                or type(settings["batch_size"]) is not int or settings["batch_size"] < 1
                or type(settings["shuffle"]) is not bool):
            raise ValueError("Online RSI requires a positive batch_size and a boolean shuffle")
    observer = config["observer"]
    base = {"max_excerpts", "max_lessons", "max_excerpt_chars", "context_tokens", "wall_seconds", "thinking"}
    extra = {"output_tokens", "observation_output_tokens", "synthesis_output_tokens",
             "max_evidence_ids_per_lesson", "output_retries", "self_consistency", "temperature", "reasoning_budget", "length_fallback"}
    if not isinstance(observer, dict) or not base <= set(observer) or set(observer) - base - extra:
        raise ValueError("Invalid RSI observer fields")
    if "output_tokens" in observer and "observation_output_tokens" in observer:
        raise ValueError("Use observation_output_tokens or legacy output_tokens, not both")
    if type(observer["thinking"]) is not bool:
        raise ValueError("RSI observer thinking must be a boolean")
    observer = config["observer"] = observer_options(observer)
    if (any(type(v) is not int or v < (0 if k == "output_retries" else 1)
            for k, v in observer.items() if k not in {"thinking", "temperature", "length_fallback", "self_consistency", "reasoning_budget"})
            or max(observer["observation_output_tokens"], observer["synthesis_output_tokens"]) >= observer["context_tokens"]):
        raise ValueError("Invalid RSI observer budgets")
    if config["strategy"] == "l1_l2":
        coach = config.get("coach")
        if (not isinstance(coach, dict)
                or set(coach) - {"steps", "wall_seconds", "command_timeout", "thinking", "temperature", "best_of_n", "reasoning_budget", "output_retries"}
                or not {"steps", "wall_seconds", "command_timeout", "thinking"} <= set(coach)
                or any(type(coach[key]) is not int or coach[key] < 1
                       for key in ("steps", "wall_seconds", "command_timeout"))
                or type(coach["thinking"]) is not bool):
            raise ValueError("Invalid RSI coach budgets")
        n = coach.setdefault("best_of_n", 3)
        if type(n) is not int or n < 1:
            raise ValueError("coach.best_of_n must be a positive integer")
        if "reasoning_budget" in coach:
            coach["reasoning_budget"] = normalize_budget(coach["reasoning_budget"], observer=False)
            coach.setdefault("output_retries", 2)
        if "output_retries" in coach and (type(coach["output_retries"]) is not int or coach["output_retries"] < 0):
            raise ValueError("coach.output_retries must be a nonnegative integer")
        resolve_sampling_config(coach)
    return config


def select_splits(dataset, ratios, seed, *, explicit=None):
    tasks = sorted(path for path in dataset.iterdir()
                   if path.is_dir() and (path / "task.toml").is_file())
    names = {task.name for task in tasks}
    workbooks = defaultdict(list)
    for task in tasks:
        workbook = task / "environment/input.xlsx"
        if workbook.is_file():
            with workbook.open("rb") as stream:
                key = ("workbook", hashlib.file_digest(stream, "sha256").hexdigest())
        else:
            key = ("task", task.name)
        workbooks[key].append(task)
    if len(workbooks) < 3:
        raise ValueError("RSI requires at least three independent task groups")
    if explicit is not None:
        train, dev, test = explicit
        if not train or not dev:
            raise ValueError("Explicit splitting requires both --train and --dev")
        test = sorted(names - set(train) - set(dev)) if test is None else test
        ids = train + dev + test
        if not test or len(set(ids)) != len(ids) or not set(ids) <= names:
            raise ValueError("Explicit splits must be nonempty, disjoint and use known task IDs")
        splits = {key: set(group) for key, group in zip(SPLITS, (train, dev, test))}
        for group in workbooks.values():
            members = {task.name for task in group}
            if sum(bool(members & split) for split in splits.values()) > 1:
                raise ValueError("Identical input workbooks cannot cross RSI splits")
        return splits
    groups = defaultdict(list)
    for workbook_tasks in workbooks.values():
        # Keep an identical workbook together even if it appears in multiple categories.
        groups[category(workbook_tasks[0]) or ""].append(tuple(task.name for task in workbook_tasks))
    rng = random.Random(seed)
    assigned = {key: [] for key in SPLITS}
    totals = dict.fromkeys(SPLITS, 0)
    for group in sorted(groups):
        batches = groups[group]
        rng.shuffle(batches)
        counts = dict.fromkeys(SPLITS, 0)
        size = sum(map(len, batches))
        for index, batch in enumerate(batches):
            remaining = len(batches) - index
            empty = [key for key in SPLITS if not counts[key]]
            eligible = empty if len(batches) >= len(SPLITS) and remaining == len(empty) else SPLITS
            key = max(eligible, key=lambda k: (size * ratios[k] - counts[k],
                                              len(tasks) * ratios[k] - totals[k]))
            assigned[key].append(batch)
            counts[key] += len(batch)
            totals[key] += len(batch)
    for key in SPLITS:
        if not assigned[key]:
            donor = max(SPLITS, key=lambda k: len(assigned[k]))
            assigned[key].append(assigned[donor].pop())
    return {key: {task for batch in batches for task in batch} for key, batches in assigned.items()}


def paired_delta(baseline, treatment):
    def rewards(result):
        return {row["task"]: row["rewards"]["reward"] for row in result["tasks"]
                if row["status"] == "completed" and "reward" in row["rewards"]}
    before, after = rewards(baseline), rewards(treatment)
    differences = {task: after[task] - before[task] for task in sorted(before.keys() & after.keys())}
    return {"paired_tasks": len(differences),
            "mean_reward_delta": sum(differences.values()) / len(differences) if differences else None,
            "task_deltas": differences}


def legacy_coach_attempt(destination, output, adapter):
    """Finish an interrupted pre-best-of-N round with its historical one-trial policy."""
    attempts = sorted(destination.glob("l2_attempt_[0-9]*"), key=lambda p: int(p.name.split("_")[-1]))
    old_attempts = [p for p in attempts if (p / "coach_task").exists()]
    source = old_attempts[-1] if old_attempts else destination
    snapshot = source / "coach_run/mini_swe.override.yaml"
    profile = source / "coach_model.yaml"
    old = yaml.safe_load(snapshot.read_text()) if snapshot.exists() else {}
    model = old.get("model") or (yaml.safe_load(profile.read_text())["model"] if profile.exists() else {})
    protocol = read_json(output / "run_protocol.json")
    original = protocol["experiment_config"]["coach"]
    if model:
        resolved = adapter.resolve_model_config()
        if any(model.get(k) != resolved[k] for k in ("name", "base_url")):
            raise ValueError("Resume the interrupted legacy coach using its saved model and endpoint")
    coach = dict(original, best_of_n=1, legacy_model=model,
                 temperature=resolve_sampling_config(model)["temperature"])
    task_config = source / "coach_task/task.toml"
    if task_config.exists():
        coach["wall_seconds"] = tomllib.loads(task_config.read_text())["agent"]["timeout_sec"]
    budgets = old.get("agent", {})
    coach["steps"] = budgets.get("step_limit", coach["steps"])
    coach["command_timeout"] = budgets.get("command_timeout_seconds", coach["command_timeout"])
    if attempts and (attempts[-1] / "coach_plan.json").exists():
        return attempts[-1], coach
    number = int(attempts[-1].name.split("_")[-1]) + 1 if attempts else 1
    work = destination / f"l2_attempt_{number}"
    work.mkdir()
    for name in ("corpus.json", "observations.json"):
        (work / name).write_bytes((destination / name).read_bytes())
    return work, coach


async def run(args):
    dataset = args.dataset.resolve()
    config = load_protocol(args.experiment_config)
    adapter = load_adapter(args.agent_config, model_config=args.model_config, prompt_config=args.prompt_config)
    options = dict(agent_config=args.agent_config, model_config=args.model_config,
                   prompt_config=args.prompt_config, environment_config=args.environment_config,
                   workers=args.workers, smoke=args.smoke, steps=args.steps)
    output = args.output.resolve()

    resume = getattr(args, "resume", False)
    if resume and config["mechanism"] != "online":
        raise ValueError("--resume currently supports online RSI only")
    l2 = config["strategy"] == "l1_l2"
    if not args.smoke and any("reasoning_budget" in config.get(role, {}) for role in ("observer", "coach")):
        check_budget_capability(config, adapter.resolve_model_config())

    async def evolve(run, task_root, ids, destination, round_number, previous=None):
        # Offline rounds are independent by design: the prior round's pack is part of the
        # observed agent's structure (it shaped the train trajectories), not a merge input,
        # so each round regenerates and replaces the whole pack. Online updates build on it.
        previous_pack = previous if config["mechanism"] == "online" else None
        if l2 and previous_pack is not None:
            previous_pack = destination / "parent_lessons.json"
            write_json(previous_pack, read_json(previous)["lesson_pack"])
        checkpoint = destination / "evolution_status.json"
        if resume and checkpoint.exists():
            saved = read_json(checkpoint)
            if saved["status"] == "failed_retained_previous":
                return previous
        final = destination / ("state.json" if l2 else "lessons.json")
        if resume and final.exists():
            # Atomic state/pack writes are completion checkpoints; L2 has already validated them.
            return final
        pack = destination / "lessons.json"
        try:
            if not (resume and pack.exists()):
                pack = await asyncio.to_thread(learn, run, task_root, ids, destination, adapter,
                                               smoke=args.smoke, round_number=round_number,
                                               observer=config["observer"], previous_pack=previous_pack, resume=resume)
        except ObserverFailure as error:
            write_json(checkpoint, {"status": "failed_retained_previous", "stage": "l1",
                "error_type": type(error).__name__, "error": str(error),
                "previous_state": str(previous) if previous else None})
            return previous
        if not l2:
            write_json(checkpoint, {"status": "completed", "stage": "l1"})
            return pack
        l2_directory, coach = destination, config["coach"]
        if resume and (destination / "coach_task").is_dir():
            l2_directory, coach = legacy_coach_attempt(destination, output, adapter)
        state = await evolve_l2(l2_directory, pack, previous, adapter=adapter,
                               settings=coach, smoke=args.smoke)
        if state != final:
            write_json(final, read_json(state))
        write_json(checkpoint, {"status": "completed", "stage": "l2", "l2_directory": str(l2_directory)})
        return final

    def subject_options(state):
        return {"rsi_state" if l2 else "lesson_pack": state}

    if config["mechanism"] == "online":
        if any(value is not None for value in (args.train, args.dev, args.test, args.train_ratio)):
            raise ValueError("Online RSI consumes the dataset sequence without split overrides")

        async def dispatch(task_root, destination, names, state):
            return await run_dataset(task_root, destination, task_names=names, **subject_options(state), **options)

        if not resume:
            output.mkdir(parents=True, exist_ok=False)
        await run_online(dataset, output, config, dispatch=dispatch, evolve=evolve, compare=paired_delta,
                         smoke=args.smoke, environment_config=args.environment_config, resume=resume)
        return

    ratios = config["split_ratios"]
    explicit = (args.train, args.dev, args.test) if any(v is not None for v in (args.train, args.dev, args.test)) else None
    if args.train_ratio is not None:
        if explicit is not None or not 0 < args.train_ratio < 1:
            raise ValueError("--train-ratio must be between 0 and 1 and cannot be combined with explicit IDs")
        remaining = 1 - args.train_ratio
        ratios = {"train": args.train_ratio, **{
            key: remaining * ratios[key] / (ratios["dev"] + ratios["test"]) for key in ("dev", "test")}}
        config["split_ratios"] = ratios
    splits = select_splits(dataset, ratios, config["shuffle_seed"], explicit=explicit)
    output.mkdir(parents=True, exist_ok=False)
    record = {key: sorted(ids) for key, ids in splits.items()}
    record.update(engineering_smoke=args.smoke, k=config["rounds"], status="running",
                  split_method="explicit" if explicit else "category_seeded_shuffle",
                  experiment_config=config, stages={}, effects={})
    protocol = output / "run_protocol.json"
    write_json(protocol, record)
    async def run_stage(round_number, split, pack=None):
        stage = f"r{round_number}_{split}"
        result = await run_dataset(dataset, output / stage, task_names=splits[split], **subject_options(pack), **options)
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
            learning = output / f"l1_round_{round_number}"
            learning.mkdir()
            pack = await evolve(output / f"r{round_number - 1}_train", dataset, splits["train"],
                                learning, round_number, states.get(round_number - 1))
            states[round_number] = pack
            await run_stage(round_number, "train", pack)
            dev = await run_stage(round_number, "dev", pack)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-ratio", type=float, help="Override the train share in the experiment config")
    parser.add_argument("--train", nargs="+", help="Explicit train IDs; use with --dev")
    parser.add_argument("--dev", nargs="+", help="Explicit dev IDs; use with --train")
    parser.add_argument("--test", nargs="+", help="Explicit test IDs; defaults to remaining tasks in explicit mode")
    parser.add_argument("--resume", action="store_true", help="Resume saved online stages; do not rerun completed streams")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--environment-config", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Scripted subject and lessons; engineering check only")
    add_config_arguments(parser, default_agent_config=DEFAULT_HARBOR_AGENT_CONFIG)
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
