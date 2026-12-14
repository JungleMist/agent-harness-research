"""RSI as an agent_research optimization: adapters, coach runner, state application, schedules."""
import asyncio
import importlib.util
import json
from types import SimpleNamespace

from harbor.agents.installed.mini_swe_agent import convert_mini_swe_agent_to_atif
from jinja2 import Template
import pytest
import yaml

from rsi import AgentState, CoachJob, LLMConfig, LLMFailure, L2, L2Settings
from rsi.atif import tool_errors
from rsi.l2 import VERIFIER
from rsi.store import read_json, write_json

from agent_research.agents.registry import load_adapter
from agent_research.common.atif import enrich_observations
from agent_research.common.paths import ROOT
from agent_research.optimizations.self_improvement.apply import apply_state
from agent_research.optimizations.self_improvement.coach import HarborCoachRunner, verified_artifact
from agent_research.optimizations.self_improvement.protocol import load_protocol, select_splits
from agent_research.optimizations.self_improvement.records import records_from_run, validate_observer_subject
from agent_research.optimizations.self_improvement.schedule import (
    Evolution, resume_record, run_online, task_order, validate_task)

DATASET = ROOT / "datasets/mini-dataset"
HARBOR_AGENT = ROOT / "configs/agents/mini_swe_harbor.yaml"


def native_messages(command="python inspect.py"):
    calls = [{"id": "bad", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}},
             {"id": "ok", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}]
    return [{"role": "system", "content": "system"},
            {"role": "user", "content": "Mention Error: in the task prompt."},
            {"role": "user", "content": "Your last output did not use any tool calls!",
             "extra": {"interrupt_type": "FormatError"}},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "bad", "content": "IndexError: invalid coordinate",
             "extra": {"returncode": 1, "raw_output": "IndexError: invalid coordinate\nfull output"}},
            {"role": "tool", "tool_call_id": "ok", "content": "/workspace", "extra": {"returncode": 0}},
            {"role": "assistant", "content": "", "tool_calls": calls[:1]},
            {"role": "tool", "tool_call_id": "bad", "content": "", "extra": {"returncode": 2}}]


def enriched(messages):
    atif = json.loads(convert_mini_swe_agent_to_atif({"messages": messages, "info": {}}, "session").model_dump_json())
    assert enrich_observations(atif, messages)
    return atif


# --- ATIF enrichment ---------------------------------------------------------------------------

def test_enriched_atif_restores_native_tool_metadata_including_dropped_observations():
    plain = json.loads(convert_mini_swe_agent_to_atif({"messages": native_messages(), "info": {}}, "s").model_dump_json())
    assert [e["kind"] for e in tool_errors(plain, "a")] == ["execution"]  # text only: return codes are lost
    atif = enriched(native_messages())
    assert atif["extra"]["observation_metadata"] == {"status": "enriched", "results": 3, "unattached": 1}
    events = list(tool_errors(atif, "a"))
    assert [(e["kind"], e["returncode"], e["tool_call_id"]) for e in events] == [
        ("call_format", None, None), ("execution", 1, "bad"), ("execution", 2, "bad")]
    assert events[1]["observation"].endswith("full output") and events[1]["calls"][0]["tool"] == "bash"
    broken = json.loads(json.dumps(atif))
    assert not enrich_observations(broken, native_messages()[:-1])
    assert broken["extra"]["observation_metadata"]["status"] == "unaligned"


# --- Records adapter -----------------------------------------------------------------------------

def fake_batch(task_root, destination, names, *, smoke=True, reward=lambda name: 0, status=lambda name: None):
    """A Harbor batch output with enriched ATIF, as run_dataset/run_harbor_task would write it."""
    destination.mkdir(parents=True)
    write_json(destination / "batch_config.json", {
        "engineering_smoke": smoke, "task_paths": [str(task_root / name) for name in names],
        "model": "engineering_smoke" if smoke else "openai/model", "composition": {"harness": "mini_swe"},
        "config_sources": {}})
    rows = []
    for name in names:
        task = destination / "tasks" / name
        trial = task / "jobs/job" / f"{name}__x"
        (trial / "agent").mkdir(parents=True)
        value = reward(name)
        write_json(trial / "result.json", {"task_name": name, "trial_name": f"{name}__x",
                                           "verifier_result": {"rewards": {"reward": value}}})
        write_json(trial / "agent/trajectory.json", enriched(native_messages(f"python {name}.py")))
        write_json(task / "status.json", status(name) or {"status": "completed", "rewards": {"reward": value}})
        rows.append({"task": name, "status": "completed", "rewards": {"reward": value}})
    return {"completed": len(rows), "errors": 0, "reward_metrics": {}, "metrics": {}, "tasks": rows}


def test_records_from_run_maps_harbor_outcomes(tmp_path):
    names = sorted(path.name for path in DATASET.iterdir() if (path / "task.toml").is_file())[:3]
    timeout = {"status": "completed", "model_failure": "AgentTimeoutError", "trial": f"{names[2]}__x",
               "rewards": {"reward": 0}}
    fake_batch(DATASET, tmp_path / "run", names, reward=lambda n: 1 if n == names[0] else None,
               status=lambda n: timeout if n == names[2] else None)
    batch, records = records_from_run(tmp_path / "run", DATASET, set(names), smoke=True, id_prefix="r1:")
    by_task = {r.task: r for r in records}
    assert [r.id for r in records] == [f"r1:{n}:1" for n in names]
    assert by_task[names[0]].outcome == "passed" and by_task[names[0]].category == "Debugging"
    assert by_task[names[1]].outcome == "unscored"
    timed_out = by_task[names[2]]
    assert (timed_out.outcome, timed_out.reward, timed_out.model_failure) == ("failed", 0, "AgentTimeoutError")
    assert timed_out.metadata["reward_source"] == "model_failure" and timed_out.atif.name == "trajectory.json"
    with pytest.raises(ValueError, match="does not match"):
        records_from_run(tmp_path / "run", DATASET, set(names[:1]), smoke=True)


# --- Evolution action ------------------------------------------------------------------------------

def state_file(tmp_path, *, smoke=False):
    state = AgentState.from_dict({
        "schema_version": 2, "max_lessons": 6, "metadata": {"engineering_smoke": smoke, "round": 2},
        "evidence_categories": {"r2:t:1": "Debugging", "r2:u:1": "Other"},
        "lessons": [{"condition": "When when saving {x}", "action": "check {{ target }}", "category": "Debugging",
                     "evidence_ids": ["r2:t:1"]},
                    {"condition": "other", "action": "skip", "category": "Other", "evidence_ids": ["r2:u:1"]}],
        "blocks": {"inspection_guidance": {"text": "Inspect {sheet} first.", "evidence_ids": ["r2:t:1"]}}})
    return state.save(tmp_path / "state.json")


def test_apply_state_routes_and_renders_literally(tmp_path):
    task = DATASET / sorted(path.name for path in DATASET.iterdir() if (path / "task.toml").is_file())[0]
    config = {"agent": {"system_template": "Base."}, "prompts": {"system_template": "Base."}}
    record = apply_state(config, task, state_file(tmp_path), smoke=False)
    rendered = Template(config["agent"]["system_template"]).render()
    assert rendered == ("Base.\n\nPrior experience (apply only when relevant):\n"
                        "- When saving {x}: check {{ target }}\n\nWorkflow guidance:\n"
                        "- inspection guidance: Inspect {sheet} first.")
    assert config["prompts"]["system_template"] == config["agent"]["system_template"]
    assert record["rsi_state"]["lesson_ids"] == ["L1-01"] and record["rsi_state"]["round"] == 2
    with pytest.raises(ValueError, match="smoke mode"):
        apply_state(config, task, state_file(tmp_path), smoke=True)


# --- Harbor coach runner ------------------------------------------------------------------------

def coach_job(tmp_path, settings, **llm):
    evidence = tmp_path / "evidence.json"
    write_json(evidence, {"l1_pack": {"evidence_categories": {"r1:t:1": None}}})
    l2 = L2(LLMConfig(model="openai/local", **llm), settings, None, None, probe=False)
    workdir = tmp_path / "attempt_001"
    workdir.mkdir()
    return CoachJob(1, workdir, evidence, VERIFIER, l2.llm, l2.coach_request(), l2.settings.steps,
                    l2.settings.wall_seconds, l2.settings.command_timeout, l2.settings.output_retries)


def accept(job_dir, reward=1):
    trial = job_dir / "coach_run/jobs/job/trial"
    trial.mkdir(parents=True)
    write_json(trial / "result.json", {"verifier_result": {"rewards": {"reward": reward}}})


@pytest.mark.parametrize("thinking, budget", [(False, None), (True, {}), (True, {"mode": "total_only"})])
def test_harbor_coach_runner_passes_request_fields_without_serializing_key(tmp_path, monkeypatch, thinking, budget):
    settings = {"steps": 2, "wall_seconds": 30, "command_timeout": 5, "thinking": thinking, "temperature": 0.6,
                **({"reasoning_budget": budget} if budget is not None else {})}
    job = coach_job(tmp_path, settings, base_url="http://localhost/v1", api_key="secret")
    seen = {}

    async def spawn(*command, **options):
        seen["command"], seen["env"] = command, options["env"]
        accept(job.workdir)

        async def wait():
            return 0
        return SimpleNamespace(wait=wait, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    runner = HarborCoachRunner({"temperature": 0.1, "thinking": True, "max_output_tokens": 999, "api_key": "x"})
    path = asyncio.run(runner.run(job))
    assert path.name == "candidate.json"
    model = yaml.safe_load((job.workdir / "coach_model.yaml").read_text())["model"]
    assert "secret" not in (job.workdir / "coach_model.yaml").read_text()
    assert model["api_key"] == "${AGENT_RESEARCH_L2_COACH_KEY}" and seen["env"]["AGENT_RESEARCH_L2_COACH_KEY"] == "secret"
    assert model["enable_thinking"] is thinking and "thinking" not in model and model["temperature"] == 0.6
    assert model["max_output_tokens"] == (999 if budget is None else 4096 if thinking else 2048)
    assert ("thinking_token_budget" in model) is (budget == {} and thinking)
    task = job.workdir / "coach_task"
    assert "/workspace/evidence.json" in (task / "instruction.md").read_text()
    assert (task / "tests/rsi_schema.py").read_text() == VERIFIER.read_text()
    assert ("--coach-output-retries" in seen["command"]) is (budget is not None)
    assert (task / "environment/rsi_schema.py").exists() is (budget is not None)
    assert runner.completed(job.workdir) is False


def test_coach_verifier_rejection_is_a_value_error(tmp_path):
    accept(tmp_path, reward=0)
    with pytest.raises(ValueError, match="did not accept"):
        verified_artifact(tmp_path / "coach_run")


def test_coach_native_budget_survives_the_harbor_launcher(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("coach_launcher", ROOT / "scripts/run_harbor_task.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    from agent_research.common.llm import resolve_thinking_config
    job = coach_job(tmp_path, {"steps": 3, "wall_seconds": 20, "command_timeout": 5, "thinking": True,
                               "reasoning_budget": {}})

    class Captured(Exception):
        pass

    async def create(_job):
        config = yaml.safe_load((job.workdir / "coach_run/mini_swe.override.yaml").read_text())
        assert config["model"]["max_output_tokens"] == 4096
        assert resolve_thinking_config(config["model"])["extra_body"]["thinking_token_budget"] == 2048
        assert config["agent"]["coach_output_retries"] == 2
        raise Captured()

    async def spawn(*command, **kwargs):
        def field(flag):
            return command[command.index(flag) + 1]
        from pathlib import Path
        await launcher.run(Path(field("--task")), Path(field("--output")), field("--model"), 3, 20, 5,
                           model_config=Path(field("--model-config")), agent_config=Path(field("--agent-config")),
                           coach_output_retries=int(field("--coach-output-retries")))

    monkeypatch.setattr(launcher.Job, "create", create)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(Captured):
        asyncio.run(HarborCoachRunner({}).run(job))


def test_coach_thinking_style_survives_the_harbor_launcher(tmp_path, monkeypatch):
    """A DeepSeek-style coach switches reasoning with its native object, not vLLM chat-template kwargs."""
    spec = importlib.util.spec_from_file_location("coach_launcher", ROOT / "scripts/run_harbor_task.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    from agent_research.common.llm import resolve_thinking_config
    job = coach_job(tmp_path, {"steps": 3, "wall_seconds": 20, "command_timeout": 5, "thinking": True,
                               "reasoning_budget": {"mode": "total_only"}})

    class Captured(Exception):
        pass

    async def create(_job):
        config = yaml.safe_load((job.workdir / "coach_run/mini_swe.override.yaml").read_text())
        assert config["model"]["thinking_style"] == "deepseek" and config["model"]["max_output_tokens"] == 4096
        assert resolve_thinking_config(config["model"]) == {"extra_body": {"thinking": {"type": "enabled"}}}
        raise Captured()

    async def spawn(*command, **kwargs):
        def field(flag):
            return command[command.index(flag) + 1]
        from pathlib import Path
        await launcher.run(Path(field("--task")), Path(field("--output")), field("--model"), 3, 20, 5,
                           model_config=Path(field("--model-config")), agent_config=Path(field("--agent-config")),
                           coach_output_retries=int(field("--coach-output-retries")))

    monkeypatch.setattr(launcher.Job, "create", create)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(Captured):
        asyncio.run(HarborCoachRunner({"thinking_style": "deepseek"}).run(job))


# --- Protocol and schedules ----------------------------------------------------------------------

def test_shipped_protocols_load_into_rsi_settings():
    for path in sorted((ROOT / "configs/experiments").glob("rsi_v*.yaml")):
        config = load_protocol(path)
        json.dumps(config)
        assert config["observer"]["max_lessons"] >= 1
        if config["strategy"] == "l1_l2":
            assert L2Settings.from_mapping(config["coach"]).steps >= 1


def make_dataset(dataset):
    for category in ("A", "B"):
        for i in range(5):
            task = dataset / f"{category}-{i}"
            (task / "environment").mkdir(parents=True)
            (task / "task.toml").write_text(f'[metadata]\ncategory = "{category}"\n')
            (task / "environment/input.xlsx").write_bytes(b"same" if i == 0 else task.name.encode())
    return dataset


def test_seeded_splits_keep_identical_workbooks_together(tmp_path):
    dataset = make_dataset(tmp_path / "dataset")
    ratios = {"train": 0.6, "dev": 0.2, "test": 0.2}
    split = select_splits(dataset, ratios, 42)
    assert split == select_splits(dataset, ratios, 42) and split != select_splits(dataset, ratios, 43)
    assert sum(map(len, split.values())) == len(set.union(*split.values())) == 10
    assert any({"A-0", "B-0"} <= ids for ids in split.values())


def experiment_script():
    spec = importlib.util.spec_from_file_location("run_rsi_experiment", ROOT / "scripts/run_rsi_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def script_args(tmp_path, dataset, config, **overrides):
    return SimpleNamespace(**{**dict(dataset=dataset, output=tmp_path / "run", experiment_config=config, train=None,
                                     dev=None, test=None, train_ratio=None, agent_config=HARBOR_AGENT, model_config=None,
                                     prompt_config=None, environment_config=None, workers=1, smoke=True, steps=None,
                                     wall_time=None, resume=False, rsi_model_config=None), **overrides})


def test_offline_multiround_uses_previous_train_and_predeclared_test_round(tmp_path, monkeypatch):
    script = experiment_script()
    config = tmp_path / "experiment.yaml"
    config.write_text(script.DEFAULT_CONFIG.read_text().replace("test_round: 2", "test_round: 1"))
    dataset = make_dataset(tmp_path / "dataset")
    learned, dispatched = [], {}

    async def dispatch(task_root, stage, *, task_names, rsi_state, **kwargs):
        dispatched[stage.name] = (task_names, rsi_state, kwargs.get("wall"))
        return {"completed": len(task_names), "errors": 0, "reward_metrics": {},
                "tasks": [{"task": task, "status": "completed",
                           "rewards": {"reward": int(rsi_state is not None)}} for task in task_names]}

    class FakeEvolution:
        provenance = None

        def __init__(self, *args, **kwargs):
            pass

        async def __call__(self, run, task_root, ids, destination, round_number, previous=None):
            learned.append((run.name, ids, round_number, previous))
            return write_json(destination / "state.json", {}) or destination / "state.json"

    monkeypatch.setattr(script, "run_dataset", dispatch)
    monkeypatch.setattr(script, "Evolution", FakeEvolution)
    args = script_args(tmp_path, dataset, config, wall_time=1234)
    asyncio.run(script.run(args))
    train = dispatched["r0_train"][0]
    assert [item[:3] for item in learned] == [("r0_train", train, 1), ("r1_train", train, 2)]
    assert learned[1][3] == args.output / "evolution_round_1/state.json"
    assert dispatched["r0_dev"][0] == dispatched["r2_dev"][0] and dispatched["r0_dev"][1] is None
    assert dispatched["r1_test"][1].parent.name == "evolution_round_1" and "r2_test" not in dispatched
    assert {budget for _, _, budget in dispatched.values()} == {1234}
    protocol = read_json(args.output / "run_protocol.json")
    assert protocol["status"] == "completed" and protocol["effects"]["r2_dev"]["mean_reward_delta"] == 1


def online_config(batch_size=1, shuffle=True, strategy="l1"):
    return {"mechanism": "online", "strategy": strategy, "shuffle_seed": 42,
            "online": {"batch_size": batch_size, "shuffle": shuffle}}


def test_online_batch_one_uses_independent_copies_and_previous_state(tmp_path):
    out = tmp_path / "out"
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

    asyncio.run(run_online(DATASET, out, online_config(), dispatch=dispatch, evolve=evolve,
                           compare=lambda control, rsi: {}, smoke=True, environment_config=None))
    protocol = read_json(out / "run_protocol.json")
    assert protocol["status"] == "completed" and len(updates) == len(protocol["batch_plan"]) - 1
    assert [task for stream, task, _ in calls if stream == "rsi"] == protocol["task_order"]
    assert [state for stream, _, state in calls if stream == "control"] == [None] * len(protocol["task_order"])
    assert [state for stream, _, state in calls if stream == "rsi"] == [None, *updates]
    assert not list(DATASET.glob("*/local-marker"))


def test_order_interleaves_shuffled_categories_and_is_repeatable(tmp_path):
    tasks = {}
    for category in ("A", "B"):
        for i in range(4):
            task = tmp_path / f"{category}{i}"
            task.mkdir()
            (task / "task.toml").write_text(f'[metadata]\ncategory = "{category}"\n')
            tasks[task.name] = task
    order = task_order(tasks, 42, True)
    assert order == task_order(dict(reversed(list(tasks.items()))), 42, True) and order != task_order(tasks, 43, True)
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
    broken = sorted(path.name for path in DATASET.iterdir() if (path / "task.toml").is_file())[0]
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

    asyncio.run(run_online(DATASET, tmp_path / "out", online_config(2, False), dispatch=dispatch, evolve=evolve,
                           compare=compare, smoke=True, environment_config=None))
    protocol = read_json(tmp_path / "out/run_protocol.json")
    first = protocol["batches"][0]
    assert first["error_tasks"] == {"control": [], "rsi": [broken]}
    assert first["excluded_from_pairing"] == protocol["excluded_from_pairing"] == [broken]
    assert broken not in compared[0] and evolved == list(range(1, len(protocol["batch_plan"])))

    async def unrecorded(task_root, destination, names, state):
        return {"completed": 0, "errors": 1, "reward_metrics": {}, "metrics": {}}
    with pytest.raises(ValueError, match="without task records"):
        asyncio.run(run_online(DATASET, tmp_path / "out2", online_config(4, False), dispatch=unrecorded, evolve=None,
                               compare=lambda control, rsi: {}, smoke=True, environment_config=None))


def result(names):
    return {"completed": len(names), "errors": 0, "reward_metrics": {}, "metrics": {},
            "tasks": [{"task": n, "status": "completed", "rewards": {"reward": 0}} for n in names]}


def test_resume_completed_streams_and_evolution(tmp_path):
    out, dispatched, evolutions = tmp_path / "out", [], []

    async def dispatch(root, dest, names, state):
        dispatched.append((dest.parent.name, root.name))
        return result(names)

    async def evolve(run, root, names, dest, index, previous):
        evolutions.append(index)
        if index == 2 and evolutions.count(2) == 1:
            raise KeyboardInterrupt("interrupt during synthesis")
        path = dest / "state.json"
        write_json(path, {})
        return path

    kwargs = dict(dispatch=dispatch, evolve=evolve, compare=lambda *a: {}, smoke=True, environment_config=None)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_online(DATASET, out, online_config(), **kwargs))
    before = list(dispatched)
    asyncio.run(run_online(DATASET, out, online_config(), resume=True, **kwargs))
    saved = read_json(out / "run_protocol.json")
    total = len(saved["batch_plan"])
    assert dispatched[:4] == before and len(dispatched) == len(set(dispatched)) == 2 * total
    assert evolutions == [1, 2, 2, *range(3, total)]
    assert saved["status"] == "completed" and len(saved["resumptions"]) == 1
    assert (out / "run_protocol.before_resume_0001.json").exists()
    asyncio.run(run_online(DATASET, out, online_config(), resume=True, **kwargs))
    assert len(dispatched) == 2 * total


def test_resume_rejects_partial_stream_without_mutating_record(tmp_path):
    out = tmp_path / "out"

    async def dispatch(root, dest, names, state):
        dest.mkdir()
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_online(DATASET, out, online_config(), dispatch=dispatch, evolve=None, compare=None,
                               smoke=True, environment_config=None))
    before = (out / "run_protocol.json").read_bytes()
    with pytest.raises(ValueError, match="partial stream"):
        resume_record(out, online_config(), smoke=True)
    assert (out / "run_protocol.json").read_bytes() == before


# --- End-to-end smoke through the real RSI methods ------------------------------------------------

def smoke_protocol(tmp_path, name, batch_size):
    config = yaml.safe_load((ROOT / "configs/experiments" / name).read_text())
    config["online"]["batch_size"] = batch_size
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_protocol(path)


def test_online_l1_l2_smoke_runs_real_methods_and_applies_state(tmp_path):
    """rsi_v3: self-consistent L1, best-of-3 coach and judge, all scripted; no Docker or model."""
    config = smoke_protocol(tmp_path, "rsi_v3.yaml", 10)
    adapter = load_adapter(HARBOR_AGENT)
    evolve = Evolution(config, adapter, smoke=True)
    received = []

    async def dispatch(task_root, destination, names, state):
        received.append((task_root.name, state))
        if state is not None:
            apply_state({"agent": {"system_template": "Base."}}, task_root / names[0], state, smoke=True)
        return fake_batch(task_root, destination, names, reward=lambda name: int(name.endswith("1")))

    asyncio.run(run_online(DATASET, tmp_path / "out", config, dispatch=dispatch, evolve=evolve, smoke=True,
                           environment_config=None))
    protocol = read_json(tmp_path / "out/run_protocol.json")
    assert protocol["status"] == "completed"
    assert [entry["evolution"]["l2_status"] for entry in protocol["batches"][:-1]] == ["accepted", "accepted"]
    states = [state for stream, state in received if stream == "rsi"]
    assert states[0] is None and states[1] != states[2]
    final = AgentState.load(states[2])
    assert final.metadata == {"engineering_smoke": True, "round": 2}
    assert final.blocks["inspection_guidance"].text.startswith("Check the target sheet")
    second = tmp_path / "out/batches/0002/evolution"
    assert read_json(second / "l1/l1_decision.json")["status"] == "agreement"
    # Online L1 builds on the parent's lessons; the evidence IDs are scoped by round.
    assert all(ref.startswith(("r1:", "r2:")) for ref in final.evidence_categories)
    assert len(read_json(second / "l2/l2_decision.json")["candidates"]) == 3


def test_observer_failure_retains_the_previous_complete_state(tmp_path, monkeypatch):
    config = smoke_protocol(tmp_path, "rsi_v2.yaml", 10)
    evolve = Evolution(config, load_adapter(HARBOR_AGENT), smoke=True)
    learn = evolve.l1.learn

    def flaky(records, workdir, **kwargs):
        if kwargs["metadata"]["round"] >= 2:
            raise LLMFailure("invalid JSON after retries")
        return learn(records, workdir, **kwargs)

    monkeypatch.setattr(evolve.l1, "learn", flaky)
    runs = []

    async def dispatch(task_root, destination, names, state):
        runs.append((task_root.name, state))
        return fake_batch(task_root, destination, names)

    asyncio.run(run_online(DATASET, tmp_path / "out", config, dispatch=dispatch, evolve=evolve, smoke=True,
                           environment_config=None))
    saved = read_json(tmp_path / "out/run_protocol.json")
    assert saved["batches"][1]["evolution"]["status"] == "failed_retained_previous"
    states = [state for stream, state in runs if stream == "rsi"]
    assert states[0] is None and states[1] == states[2] is not None
    assert all(state is None for stream, state in runs if stream == "control")


def test_smoke_selects_scripted_transport_and_coach_runner():
    protocol = load_protocol(ROOT / "configs/experiments/rsi_v2.yaml")
    smoke = Evolution(protocol, load_adapter(HARBOR_AGENT), smoke=True)
    assert type(smoke.l2.runner).__name__ == "ScriptedCoachRunner" and smoke.llm.model == "engineering_smoke"
    real = Evolution(protocol, load_adapter(HARBOR_AGENT, model_config=ROOT / "configs/models/remote.yaml"), smoke=False)
    assert isinstance(real.l2.runner, HarborCoachRunner)


def test_rsi_transport_switches_thinking_with_the_profile_style(tmp_path, monkeypatch):
    """Judges and the length fallback send thinking=False; it must reach the endpoint in its own dialect."""
    from agent_research.optimizations.self_improvement import transport
    from agent_research.optimizations.self_improvement.transport import client_factory, llm_config
    from rsi import Sampling
    sent = []

    class Transport:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def request(self, messages, **options):
            sent.append(options)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
                                   usage=None)

    monkeypatch.setattr(transport, "ChatTransport", Transport)
    vllm = llm_config(load_adapter(HARBOR_AGENT, model_config=ROOT / "configs/models/remote.yaml"), smoke=False)
    deepseek = llm_config(external_rsi_model(), smoke=False)
    for llm, on, off in ((vllm, {"chat_template_kwargs": {"enable_thinking": True}},
                           {"chat_template_kwargs": {"enable_thinking": False}}),
                         (deepseek, {"thinking": {"type": "enabled"}}, {"thinking": {"type": "disabled"}})):
        adapter = load_adapter(HARBOR_AGENT, model_config=ROOT / (
            "configs/models/remote.yaml" if llm is vllm else "configs/models/remote_deepseek_flash_rsi.yaml"))
        client = client_factory(adapter)(llm, Sampling(0, 1), 30)
        assert client.transport.kwargs["model_name"] == llm.model
        for thinking, expected in ((True, on), (False, off), (None, None)):
            client.complete([{"role": "user", "content": "x"}], max_tokens=5, response_format={}, thinking=thinking)
            assert sent[-1].get("extra_body") == expected


# --- External RSI model ---------------------------------------------------------------------------

def external_rsi_model():
    return load_adapter(HARBOR_AGENT, model_config=ROOT / "configs/models/remote_deepseek_flash_rsi.yaml")


def test_external_rsi_model_observes_and_coaches_with_its_own_profile():
    protocol = load_protocol(ROOT / "configs/experiments/rsi_v4_external_coach.yaml")
    subject = load_adapter(HARBOR_AGENT, model_config=ROOT / "configs/models/remote.yaml")
    self_coached = Evolution(protocol, subject, smoke=False)
    external = Evolution(protocol, subject, smoke=False, rsi_model=external_rsi_model())
    assert self_coached.llm.model == subject.resolve_model_config()["name"]
    assert self_coached.l2.runner.model_profile == subject.config["model"] and not self_coached.external
    assert external.llm.model == "openai/deepseek-flash" != subject.resolve_model_config()["name"]
    assert external.l2.runner.model_profile == external.rsi_model.config["model"]
    assert external.l2.runner.model_profile["thinking_style"] == "deepseek"
    provenance = external.provenance
    assert provenance["external_rsi_model"] and provenance["model"] == "openai/deepseek-flash"
    assert provenance["model_config"] == external.rsi_model.config_sources["model"]
    serialized = json.dumps(provenance)
    assert "api_key" not in serialized
    if external.llm.api_key:
        assert external.llm.api_key not in serialized
    smoke = Evolution(protocol, subject, smoke=True, rsi_model=external_rsi_model())
    assert smoke.llm.model == "engineering_smoke" and type(smoke.l2.runner).__name__ == "ScriptedCoachRunner"


def test_observer_validation_separates_the_subject_from_the_external_rsi_model(tmp_path):
    protocol = load_protocol(ROOT / "configs/experiments/rsi_v4_external_coach.yaml")
    subject = load_adapter(HARBOR_AGENT, model_config=ROOT / "configs/models/remote.yaml")
    observer = Evolution(protocol, subject, smoke=False, rsi_model=external_rsi_model()).llm
    batch = {"model": subject.resolve_model_config()["name"], "composition": {"harness": "mini_swe"}}
    validate_observer_subject(batch, subject, observer, tmp_path, external=True)
    provenance = read_json(tmp_path / "observer_provenance.json")
    assert provenance["external_rsi_model"] and provenance["model"] == observer.model
    assert provenance["subject_model"] == batch["model"]
    with pytest.raises(ValueError, match="does not match subject"):
        validate_observer_subject({**batch, "model": "openai/other"}, subject, observer, tmp_path, external=True)
    with pytest.raises(ValueError, match="Observer harness"):
        validate_observer_subject({**batch, "composition": {"harness": "micro"}}, subject, observer, tmp_path,
                                  external=True)
    # Without an external model the observer must still be the subject's own model.
    with pytest.raises(ValueError, match="Observer model"):
        validate_observer_subject(batch, subject, observer, tmp_path)
    self_coached = Evolution(protocol, subject, smoke=False).llm
    assert self_coached.model == batch["model"]
    validate_observer_subject(batch, subject, self_coached, tmp_path)
    assert not read_json(tmp_path / "observer_provenance.json")["external_rsi_model"]


def test_online_records_the_rsi_model_and_resume_rejects_another_one(tmp_path):
    out = tmp_path / "out"
    identity = {"model": "openai/deepseek-flash", "endpoint_sha256": "abc", "external_rsi_model": True}

    async def dispatch(root, dest, names, state):
        return result(names)

    async def evolve(run, root, names, dest, index, previous):
        path = dest / "state.json"
        write_json(path, {})
        return path

    kwargs = dict(dispatch=dispatch, evolve=evolve, compare=lambda *a: {}, smoke=True, environment_config=None)
    asyncio.run(run_online(DATASET, out, online_config(10, False), rsi_model=identity, **kwargs))
    protocol = read_json(out / "run_protocol.json")
    assert protocol["status"] == "completed" and protocol["rsi_model"] == identity
    asyncio.run(run_online(DATASET, out, online_config(10, False), resume=True, rsi_model=identity, **kwargs))
    assert read_json(out / "run_protocol.json") == protocol  # a completed run is a no-op
    with pytest.raises(ValueError, match="RSI model"):
        resume_record(out, online_config(10, False), smoke=True, rsi_model={**identity, "model": "openai/other"})
    with pytest.raises(ValueError, match="RSI model"):
        resume_record(out, online_config(10, False), smoke=True)


def test_online_external_coach_smoke_runs_real_methods(tmp_path):
    """rsi_v4: the external profile drives observer and coach, all scripted; no Docker or model."""
    config = smoke_protocol(tmp_path, "rsi_v4_external_coach.yaml", 10)
    evolve = Evolution(config, load_adapter(HARBOR_AGENT), smoke=True, rsi_model=external_rsi_model())

    async def dispatch(task_root, destination, names, state):
        return fake_batch(task_root, destination, names, reward=lambda name: int(name.endswith("1")))

    asyncio.run(run_online(DATASET, tmp_path / "out", config, dispatch=dispatch, evolve=evolve, smoke=True,
                           environment_config=None, rsi_model=evolve.provenance))
    protocol = read_json(tmp_path / "out/run_protocol.json")
    assert protocol["status"] == "completed" and protocol["rsi_model"]["external_rsi_model"]
    assert protocol["rsi_model"]["model"] == "engineering_smoke"
    assert [entry["evolution"]["l2_status"] for entry in protocol["batches"][:-1]] == ["accepted", "accepted"]
