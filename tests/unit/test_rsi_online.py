import asyncio
import json

import pytest

from agent_research.benchmarks.rsi_online import run_online, task_order, validate_task
from agent_research.common.paths import ROOT


def test_online_batch_one_uses_independent_copies_and_previous_state(tmp_path):
    dataset = ROOT / "datasets/mini-dataset"
    out = tmp_path / "out"
    out.mkdir()
    config = {"mechanism": "online", "strategy": "l1", "shuffle_seed": 42,
              "online": {"batch_size": 1, "shuffle": True}}
    calls, updates = [], []

    async def dispatch(task_root, destination, names, state):
        stream = task_root.name
        task, = names
        other = "control" if stream == "rsi" else "rsi"
        marker = task_root / task / "local-marker"
        assert not marker.exists()
        marker.write_text(stream)
        sibling = task_root.parent / other / task / marker.name
        assert not sibling.exists() or sibling.read_text() == other
        calls.append((stream, task, state))
        return {"completed": 1, "errors": 0, "reward_metrics": {}, "metrics": {}}

    async def evolve(source, task_root, names, dest, index, previous):
        assert source.name == task_root.name == "rsi"
        assert calls[-2][1] == calls[-1][1] == next(iter(names))
        assert previous == (updates[-1] if updates else None)
        state = dest / "state.json"
        state.write_text("{}")
        updates.append(state)
        return state

    asyncio.run(run_online(dataset, out, config, dispatch=dispatch, evolve=evolve,
                           compare=lambda control, rsi: {}, smoke=True, environment_config=None))
    protocol = json.loads((out / "run_protocol.json").read_text())
    assert protocol["status"] == "completed"
    assert len(updates) == len(protocol["batch_plan"]) - 1
    assert [task for stream, task, _ in calls if stream == "rsi"] == protocol["task_order"]
    assert [task for stream, task, _ in calls if stream == "control"] == protocol["task_order"]
    assert [state for stream, _, state in calls if stream == "control"] == [None] * len(protocol["task_order"])
    assert [state for stream, _, state in calls if stream == "rsi"] == [None, *updates]
    assert not list(dataset.glob("*/local-marker"))


def test_order_interleaves_shuffled_categories_and_is_repeatable(tmp_path):
    tasks = {}
    for category in ("A", "B"):
        for i in range(4):
            task = tmp_path / f"{category}{i}"
            task.mkdir()
            (task / "task.toml").write_text(f'[metadata]\ncategory = "{category}"\n')
            tasks[task.name] = task
    order = task_order(tasks, 42, True)
    assert order == task_order(dict(reversed(list(tasks.items()))), 42, True)
    assert order != task_order(tasks, 43, True)
    assert task_order(tasks, 42, False) == sorted(tasks)
    assert all(left[0] != right[0] for left, right in zip(order, order[1:]))


def test_online_rejects_shared_writable_bind(tmp_path):
    (tmp_path / "task.toml").write_text('[environment]\ndocker_image = "example:local"\n')
    env = tmp_path / "environment"
    env.mkdir()
    (env / "docker-compose.yaml").write_text(
        "services:\n  main:\n    volumes:\n      - type: bind\n        source: /tmp/shared\n"
        "        target: /work\n        read_only: false\n")
    with pytest.raises(ValueError, match="read-only binds"):
        validate_task(tmp_path)


def test_online_errors_are_recorded_excluded_from_pairing_and_do_not_stop(tmp_path):
    dataset = ROOT / "datasets/mini-dataset"
    out = tmp_path / "out"
    out.mkdir()
    config = {"mechanism": "online", "strategy": "l1", "shuffle_seed": 42,
              "online": {"batch_size": 2, "shuffle": False}}
    broken = sorted(path.name for path in dataset.iterdir() if (path / "task.toml").is_file())[0]
    compared, evolved = [], []

    async def dispatch(task_root, destination, names, state):
        failing = task_root.name == "rsi" and broken in names
        rows = [{"task": name, "status": "error" if failing and name == broken else "completed",
                 "rewards": None if failing and name == broken else {"reward": 0.0}} for name in names]
        errors = sum(row["status"] == "error" for row in rows)
        return {"completed": len(rows) - errors, "errors": errors, "reward_metrics": {}, "metrics": {}, "tasks": rows}

    async def evolve(source, task_root, names, dest, index, previous):
        evolved.append(index)
        state = dest / "state.json"
        state.write_text("{}")
        return state

    def compare(control, rsi):
        compared.append(sorted(row["task"] for row in rsi["tasks"] if row["status"] == "completed"))
        return {}

    asyncio.run(run_online(dataset, out, config, dispatch=dispatch, evolve=evolve,
                           compare=compare, smoke=True, environment_config=None))
    protocol = json.loads((out / "run_protocol.json").read_text())
    assert protocol["status"] == "completed"
    assert len(protocol["batches"]) == len(protocol["batch_plan"])
    first = protocol["batches"][0]
    assert first["error_tasks"] == {"control": [], "rsi": [broken]}
    assert first["excluded_from_pairing"] == protocol["excluded_from_pairing"] == [broken]
    assert broken not in compared[0]
    assert evolved == list(range(1, len(protocol["batch_plan"])))


def test_online_error_count_without_task_records_still_fails(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    config = {"mechanism": "online", "strategy": "l1", "shuffle_seed": 42,
              "online": {"batch_size": 4, "shuffle": False}}

    async def dispatch(task_root, destination, names, state):
        return {"completed": 0, "errors": 1, "reward_metrics": {}, "metrics": {}}

    with pytest.raises(ValueError, match="without task records"):
        asyncio.run(run_online(ROOT / "datasets/mini-dataset", out, config, dispatch=dispatch, evolve=None,
                               compare=lambda control, rsi: {}, smoke=True, environment_config=None))
