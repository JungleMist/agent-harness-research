import json

import pytest
from jinja2 import Template

from agent_research.optimizations.self_improvement import apply_lessons, collect_evidence


def test_lesson_routes_and_is_rendered_literally(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('[metadata]\ncategory = "Debugging"\n')
    pack = tmp_path / "pack.json"
    data = {"schema_version": 1, "engineering_smoke": False,
            "evidence_categories": {"t:1": "Debugging", "u:1": "Other"},
            "lessons": [
                {"condition": "When when editing", "action": "keep {{ literal }}",
                 "category": "Debugging", "evidence_ids": ["t:1"]},
                {"condition": "editing", "action": "different rule",
                 "category": "Other", "evidence_ids": ["u:1"]}]}
    pack.write_text(json.dumps(data))
    config = {"agent": {"system_template": "Base"}, "prompts": {"system_template": "Base"}}
    record = apply_lessons(config, task, pack, smoke=False)
    rendered = Template(config["prompts"]["system_template"]).render()
    assert record["l1_lessons"]["ids"] == ["L1-01"]
    assert "- When editing:" in rendered
    assert "keep {{ literal }}" in rendered and "different rule" not in rendered
    data["lessons"][0]["evidence_ids"] = ["unknown"]
    pack.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="known evidence"):
        apply_lessons(config, task, pack, smoke=False)


def test_corpus_rejects_dev_before_export(tmp_path):
    (tmp_path / "batch_config.json").write_text(json.dumps(
        {"engineering_smoke": False, "task_paths": [str(tmp_path / "dev")]}))
    with pytest.raises(ValueError, match="train split"):
        collect_evidence(tmp_path, tmp_path, {"train"}, smoke=False)
    assert not (tmp_path / "trajectories").exists()


@pytest.fixture
def experiment_script():
    import importlib.util
    from agent_research.common.paths import ROOT

    spec = importlib.util.spec_from_file_location("run_rsi_experiment", ROOT / "scripts/run_rsi_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_dataset(dataset):
    for category in ("A", "B"):
        for i in range(5):
            task = dataset / f"{category}-{i}"
            (task / "environment").mkdir(parents=True)
            (task / "task.toml").write_text(f'[metadata]\ncategory = "{category}"\n')
            content = b"same" if i == 0 else task.name.encode()
            (task / "environment/input.xlsx").write_bytes(content)
    return dataset


def test_seeded_splits_keep_identical_workbooks_together(tmp_path, experiment_script):
    dataset = make_dataset(tmp_path / "dataset")
    ratios = {"train": 0.6, "dev": 0.2, "test": 0.2}
    split = experiment_script.select_splits(dataset, ratios, 42)
    assert split == experiment_script.select_splits(dataset, ratios, 42)
    assert split != experiment_script.select_splits(dataset, ratios, 43)
    assert sum(map(len, split.values())) == len(set.union(*split.values())) == 10
    assert all(ids for ids in split.values())
    assert any({"A-0", "B-0"} <= ids for ids in split.values())


def test_multiround_uses_previous_train_and_predeclared_test_round(tmp_path, monkeypatch, experiment_script):
    import asyncio
    from types import SimpleNamespace

    script = experiment_script
    config = tmp_path / "experiment.yaml"
    config.write_text(script.DEFAULT_CONFIG.read_text().replace("test_round: 2", "test_round: 1"))
    dataset = make_dataset(tmp_path / "dataset")
    output = tmp_path / "run"
    learned, dispatched = [], {}

    async def dispatch(dataset, stage, *, task_names, lesson_pack, **kwargs):
        dispatched[stage.name] = (task_names, lesson_pack)
        return {"completed": len(task_names), "errors": 0, "reward_metrics": {},
                "tasks": [{"task": task, "status": "completed",
                           "rewards": {"reward": int(lesson_pack is not None)}} for task in task_names]}

    def learn(run, dataset, train, destination, adapter, *, round_number, **kwargs):
        learned.append((run.name, train, round_number))
        pack = destination / "lessons.json"
        pack.write_text("{}")
        return pack

    monkeypatch.setattr(script, "load_adapter", lambda *a, **kw: None)
    monkeypatch.setattr(script, "run_dataset", dispatch)
    monkeypatch.setattr(script, "learn", learn)
    args = SimpleNamespace(dataset=dataset, output=output, experiment_config=config,
                           train=None, dev=None, test=None, train_ratio=None, agent_config=None,
                           model_config=None, prompt_config=None, environment_config=None,
                           workers=1, smoke=True, steps=None)
    asyncio.run(script.run(args))
    train = dispatched["r0_train"][0]
    assert learned == [("r0_train", train, 1), ("r1_train", train, 2)]
    assert dispatched["r0_dev"][0] == dispatched["r2_dev"][0]
    assert dispatched["r0_test"][0] == dispatched["r1_test"][0]
    assert dispatched["r0_test"][1] is None
    assert dispatched["r1_test"][1].parent.name == "l1_round_1"
    assert "r2_test" not in dispatched
    protocol = json.loads((output / "run_protocol.json").read_text())
    assert protocol["status"] == "completed"
    assert protocol["effects"]["r2_dev"]["mean_reward_delta"] == 1



def test_scored_timeout_without_trace_skips_update(tmp_path, monkeypatch):
    import asyncio
    from agent_research.optimizations import rsi_l2, self_improvement

    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_config.json").write_text("{}")
    monkeypatch.setattr(self_improvement, "collect_evidence",
                        lambda *args, **kwargs: ({}, [{"model_failure": "AgentTimeoutError"}], [], []))
    pack = self_improvement.learn(
        run, tmp_path, {"task"}, tmp_path, None, smoke=False, round_number=1,
        observer={"max_excerpts": 1, "max_excerpt_chars": 20, "max_lessons": 2, "output_tokens": 40})
    assert json.loads(pack.read_text())["lessons"] == []
    state = asyncio.run(rsi_l2.evolve_l2(tmp_path, pack, None, adapter=None, settings={}, smoke=False))
    assert json.loads(state.read_text())["blocks"] == {}
    assert json.loads((tmp_path / "l2_decision.json").read_text())["status"] == "skipped_no_evidence"


def test_tool_errors_are_collected_outside_excerpts_and_used_for_lessons(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent_research.optimizations import self_improvement

    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    dataset = tmp_path / "dataset"
    task = dataset / "train"
    task.mkdir(parents=True)
    (task / "task.toml").write_text('[metadata]\ncategory = "Debugging"\n')
    run = tmp_path / "run"
    put(run / "batch_config.json", {
        "engineering_smoke": False, "task_paths": [str(task)], "model": "model",
        "composition": {"harness": "mini_swe"}, "config_sources": {},
    })
    trial = run / "tasks/train/jobs/job/train__first"
    put(trial / "result.json", {"task_name": "train", "verifier_result": {"rewards": {"reward": 1}}})
    # ATIF lacks the native exit code and its excerpt omits the middle step.
    steps = [{"step_id": i, "message": f"step {i}"} for i in range(1, 12)]
    put(trial / "agent/trajectory.json", {"steps": steps})
    calls = [{"id": "bad", "function": {"name": "bash", "arguments": '{"command":"python inspect.py"}'}},
             {"id": "ok", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}]
    messages = [{"role": "user", "content": "Mention Error: in the task prompt."},
                {"role": "assistant", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "bad", "content": "IndexError: invalid coordinate",
                 "extra": {"returncode": 1, "raw_output": "IndexError: invalid coordinate\nfull output"}},
                {"role": "tool", "tool_call_id": "ok", "content": "/workspace"},
                {"role": "assistant", "tool_calls": calls[:1]},
                {"role": "user", "content": "Invalid call arguments", "extra": {"interrupt_type": "FormatError"}},
                {"role": "assistant", "tool_calls": calls[:1]},
                {"role": "tool", "tool_call_id": "bad", "content": "", "extra": {"returncode": 2}}]
    put(trial / "agent/mini-swe-agent.trajectory.json", {"messages": messages})

    # Old runs can contain only ATIF. Unscored tool errors still have a usable diagnostic.
    trial = run / "tasks/train/jobs/job/train__second"
    put(trial / "result.json", {"task_name": "train"})
    put(trial / "agent/trajectory.json", {"steps": [
        {"step_id": 42, "tool_calls": [{"tool_call_id": "call", "function_name": "view_xlsx",
                                        "arguments": {"file_path": "sheet.xlsx"}}],
         "observation": {"results": [{"source_call_id": "call", "content": {"error": "Missing file"}}]}}
    ]})

    adapter = SimpleNamespace(
        resolve_model_config=lambda: {"name": "model", "api_key": None, "base_url": None},
        resolve_request_config=lambda: {"request_timeout": 10, "retry": {}},
        config={"model": {}}, config_sources={}, manifest=SimpleNamespace(name="mini_swe"),
    )
    recorded = []
    transport_options = {}

    class Observer:
        def __init__(self, **kwargs):
            transport_options.update(kwargs)

        def request(self, messages, **kwargs):
            recorded.append(messages)
            data = json.loads(messages[1]["content"])
            if "observations" in data:
                ref = data["observations"][0]["id"]
                response = {"lessons": [{
                    "condition": "indexing an openpyxl worksheet by row",
                    "action": "Use one-based row indices.",
                    "category": None, "evidence_ids": [ref],
                }]}
            else:
                response = {"observation": "Worksheet rows are one-based."}
            return SimpleNamespace(usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])

        def serialize(self):
            return {}

    monkeypatch.setattr(self_improvement, "ChatTransport", Observer)
    monkeypatch.setattr(self_improvement, "count_tokens", lambda *a: 1)
    pack = self_improvement.learn(
        run, dataset, {"train"}, tmp_path, adapter, smoke=False, round_number=1,
        observer={"max_excerpts": 2, "max_excerpt_chars": 60, "max_lessons": 2,
                  "output_tokens": 1200, "context_tokens": 8000, "wall_seconds": 60, "thinking": False},
    )
    # The observer's own switch applies even though the subject model leaves thinking unset.
    assert transport_options["model_kwargs"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}

    corpus = json.loads((tmp_path / "corpus.json").read_text())
    execution, malformed, silent, atif = corpus["tool_errors"]
    assert execution["outcome"] == "passed" and execution["returncode"] == 1
    assert execution["message_index"] == 2 and execution["observation"].endswith("full output")
    assert execution["calls"][0]["id"] == "bad" and len(execution["calls"]) == 1
    assert malformed["kind"] == "call_format" and malformed["message_index"] == 5
    assert silent["returncode"] == 2
    assert atif["outcome"] == "unscored" and atif["step_id"] == 42
    assert atif["diagnostic"] == "Missing file" and atif["calls"][0]["tool"] == "view_xlsx"
    assert [item["id"] for item in corpus["selected_tool_errors"]] == [execution["id"]]
    assert len(corpus["selected"]) == 1
    assert len(recorded) == 3
    assert "tool call mistake" in recorded[0][0]["content"]
    assert "Cite the corresponding tool-error ID" in recorded[-1][0]["content"]
    assert json.loads(pack.read_text())["lessons"][0]["evidence_ids"] == [execution["id"]]
