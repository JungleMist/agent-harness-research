"""RSI experiment protocol: schedule fields plus validated RSI method settings."""
from collections import defaultdict
import hashlib
import random

import yaml

from rsi import L1Settings, L2Settings

from agent_research.optimizations.self_improvement.records import category

SPLITS = ("train", "dev", "test")
STRATEGIES = ("l1", "l1_l2")
MECHANISMS = ("offline", "online")


def load_protocol(path):
    """Return a JSON-serializable protocol; observer/coach hold the resolved RSI settings."""
    config = yaml.safe_load(path.read_text())
    required = {"shuffle_seed", "observer"}
    allowed = required | {"split_ratios", "rounds", "test_round", "mechanism", "strategy", "online", "coach"}
    if not isinstance(config, dict) or not required <= set(config) or set(config) - allowed:
        raise ValueError("Invalid RSI experiment configuration fields")
    config.setdefault("mechanism", "offline")
    config.setdefault("strategy", "l1")
    if config["mechanism"] not in MECHANISMS or config["strategy"] not in STRATEGIES:
        raise ValueError(f"Supported mechanisms: {', '.join(MECHANISMS)}. Available strategies: {', '.join(STRATEGIES)}")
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
    config["observer"] = L1Settings.from_mapping(config["observer"]).to_dict()
    if config["strategy"] == "l1_l2" or "coach" in config:
        # An l1 protocol may declare (unused) coach settings; they must still be valid.
        config["coach"] = L2Settings.from_mapping(config.get("coach")).to_dict()
    return config


def select_splits(dataset, ratios, seed, *, explicit=None):
    tasks = sorted(path for path in dataset.iterdir() if path.is_dir() and (path / "task.toml").is_file())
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
            key = max(eligible, key=lambda k: (size * ratios[k] - counts[k], len(tasks) * ratios[k] - totals[k]))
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
