"""Offline checks through protocol parsing, learning, transport and coach submission."""
import importlib.util
import json
from types import SimpleNamespace

import pytest
import yaml

from agent_research.common.paths import ROOT
from agent_research.optimizations import rsi_budget, self_improvement as l1
from agent_research.optimizations.rsi_observer import ObserverFailure


def protocol(tmp_path, **observer_options):
    spec = importlib.util.spec_from_file_location("rsi_runner", ROOT / "scripts/run_rsi_experiment.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    data = yaml.safe_load((ROOT / "configs/experiments/rsi_v2.yaml").read_text())
    data["observer"].update(self_consistency={}, **observer_options)
    data["coach"]["reasoning_budget"] = {}
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(data))
    return runner.load_protocol(path)


def test_resolved_limits_and_unsupported_endpoint(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    observer, coach = config["observer"], config["coach"]
    assert (observer["self_consistency"]["n"], observer["temperature"]) == (3, .7)
    assert (observer["observation_output_tokens"], observer["synthesis_output_tokens"]) == (2560, 4096)
    assert rsi_budget.request_budget(coach["reasoning_budget"], True, "coach") == (
        {"enable_thinking": True, "thinking_token_budget": 2048}, 4096)
    schema = {"paths": {"/v1/chat/completions": {"post": {"requestBody": {"content": {
        "application/json": {"schema": {"$ref": "#/components/schemas/Chat"}}}}}}},
        "components": {"schemas": {"Chat": {"properties": {}}}}}
    def get(url, **kwargs):
        assert url == "http://example.test/openapi.json"
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: schema)
    monkeypatch.setattr(rsi_budget.httpx, "get", get)
    model = {"base_url": "http://example.test/v1"}
    with pytest.raises(ValueError, match="does not advertise"):
        rsi_budget.check_budget_capability(config, model)
    schema["components"]["schemas"]["Chat"]["properties"]["thinking_token_budget"] = {}
    rsi_budget.check_budget_capability(config, model)
    for role in ("observer", "coach"):
        config[role]["reasoning_budget"]["mode"] = "total_only"
    monkeypatch.setattr(rsi_budget.httpx, "get", lambda *a, **k: pytest.fail("unexpected HTTP request"))
    rsi_budget.check_budget_capability(config, model)
    assert rsi_budget.request_budget(coach["reasoning_budget"], True, "coach") == ({"enable_thinking": True}, 4096)


def fake_learn(tmp_path, monkeypatch, reply, **options):
    observer = protocol(tmp_path, **options)["observer"]
    evidence = [{"id": "e1", "category": None, "excerpt": ["error"]}]
    batch = {"model": "fake", "composition": {"harness": "mini_swe"}}
    l1.write_json(tmp_path / "batch_config.json", batch)
    monkeypatch.setattr(l1, "collect_evidence", lambda *a, **kw: (batch, [], evidence, []))
    monkeypatch.setattr(l1, "count_tokens", lambda *a: 10)
    class Transport:
        def __init__(self, **kwargs):
            self.kwargs = kwargs["model_kwargs"]
        def serialize(self):
            return {}
        def request(self, messages, **kwargs):
            content, reason = reply(self.kwargs, messages, kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                   finish_reason=reason)], usage=None)
    monkeypatch.setattr(l1, "ChatTransport", Transport)
    adapter = SimpleNamespace(config={"model": {"temperature": 0}}, config_sources={},
        manifest=SimpleNamespace(name="mini_swe"),
        resolve_model_config=lambda: {"name": "fake", "api_key": None, "base_url": None},
        resolve_request_config=lambda: {"request_timeout": 1, "retry": {}})
    def learn(resume=False, smoke=False):
        return l1.learn(tmp_path, tmp_path, [], tmp_path, adapter, smoke=smoke, round_number=1,
                        observer=observer, resume=resume)
    return learn


def test_independent_trajectories_group_support_choose_original_pack_and_resume(tmp_path, monkeypatch):
    observed, packs, judged = [], [], []
    def reply(model, messages, kw):
        inputs = json.loads(messages[-1]["content"])
        thinking = kw["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        if "candidates" in inputs:
            assert not thinking and model["temperature"] == 0
            assert sorted(c["independent_samples"] for c in inputs["candidates"].values()) == [1, 2]
            name = next(k for k, c in inputs["candidates"].items() if c["independent_samples"] == 1)
            judged.append(name)
            if len(judged) == 1:
                return json.dumps({"candidate_id": name, "reason": "x", "evidence_ids": ["wrong"]}), "stop"
            assert "evidence_ids" in messages[0]["content"]
            return json.dumps({"candidate_id": name, "reason": "diagnostic supports it", "evidence_ids": ["e1"]}), "stop"
        assert model["temperature"] == .7 and thinking and kw["extra_body"]["thinking_token_budget"] == 2048
        if "id" in inputs:
            observed.append(inputs)
            return json.dumps({"observation": f"sample {len(observed)}"}), "stop"
        assert inputs["observations"][0]["observation"] == f"sample {len(observed)}"
        lessons = [{"condition": "editing", "action": "verify", "category": None, "evidence_ids": ["e1"]}]
        packs.append(lessons if len(observed) == 3 else [])
        return json.dumps({"lessons": packs[-1]}), "stop"
    learn = fake_learn(tmp_path, monkeypatch, reply)
    path = learn()
    assert len(observed) == len(packs) == 3 and observed.count(observed[0]) == 3
    assert l1.read_json(path)["lessons"] == packs[-1]
    assert l1.read_json(tmp_path / "l1_decision.json")["selected_id"] == "003"
    assert l1.read_json(tmp_path / "observations.json")["calls"][0]["response"] == '{"observation": "sample 3"}'
    learn(resume=True)
    assert len(observed) == 3 and len(judged) == 2


def test_one_nonreasoning_fallback_and_resume_exhaustion(tmp_path, monkeypatch):
    requests = []
    def reply(model, messages, kw):
        requests.append((kw["extra_body"], kw["max_tokens"]))
        if len(requests) == 2:
            raise KeyboardInterrupt()
        return None, "length"
    learn = fake_learn(tmp_path, monkeypatch, reply)
    with pytest.raises(KeyboardInterrupt):
        learn()
    with pytest.raises(ObserverFailure, match="All L1 trajectories failed"):
        learn(resume=True)
    assert len(requests) == 6 and [cap for body, cap in requests] == [2560, 512] * 3
    assert requests[1][0] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert not (tmp_path / "lessons.json").exists()
    assert l1.read_json(tmp_path / "l1_decision.json")["status"] == "failed_retained_previous"


def test_only_surviving_candidate_and_smoke(tmp_path, monkeypatch):
    replies = iter([(None, "length"), (None, "length"), ('{"observation":"ok"}', "stop"), ('{"lessons":[]}', "stop")])
    learn = fake_learn(tmp_path, monkeypatch, lambda *args: next(replies), output_retries=0)
    assert l1.read_json(learn())["lessons"] == []
    assert l1.read_json(tmp_path / "l1_decision.json")["status"] == "single_valid"
    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    learn = fake_learn(smoke_dir, monkeypatch, lambda *a: pytest.fail("unexpected smoke model request"))
    assert l1.read_json(learn(smoke=True))["engineering_smoke"]
    assert len(l1.read_json(smoke_dir / "l1_decision.json")["candidates"]) == 3


def test_same_coach_gets_bounded_schema_reminders():
    from agent_research.agents.mini_swe.environment import CoachSubmissionEnvironment, Submitted
    fake = SimpleNamespace(config=SimpleNamespace(cwd="/workspace", timeout=2))
    outcomes = iter([1, 0])
    fake.execute = lambda *a, **kw: {"returncode": next(outcomes), "output": "Rejected L2 candidate: invalid fields"}
    marker = {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "returncode": 0}
    env = CoachSubmissionEnvironment(fake, 2)
    bad = dict(marker)
    env._check_finished(bad)
    assert bad["returncode"] == 1 and "reminder 1/2" in bad["output"]
    with pytest.raises(Submitted):
        env._check_finished(dict(marker))
    env = CoachSubmissionEnvironment(fake, 0)
    with pytest.raises(Submitted):
        env._check_finished(dict(marker))


def test_interrupted_coach_keeps_spent_reminders(tmp_path, monkeypatch):
    import asyncio
    from agent_research.optimizations import rsi_l2
    seen = []
    async def interrupted(directory, evidence, *, adapter, settings):
        seen.append(settings["output_retries"])
        run = directory / "coach_run"
        run.mkdir()
        if len(seen) == 1:
            l1.write_json(run / "coach_format_reminders.json", ["invalid category"])
            raise KeyboardInterrupt()
        path = directory / "candidate.json"
        l1.write_json(path, {})
        return path
    monkeypatch.setattr(rsi_l2, "coach_trial", interrupted)
    pack = {"lessons": [], "max_lessons": 6, "evidence_categories": {}}
    async def capture():
        return await rsi_l2.capture_candidate(tmp_path, {}, pack, {}, adapter=None, smoke=False, index=1,
                                              settings={"output_retries": 2})
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(capture())
    assert asyncio.run(capture())["status"] == "valid"
    assert seen == [2, 1]


def test_coach_native_budget_survives_the_harbor_launcher(tmp_path, monkeypatch):
    import asyncio
    from agent_research.optimizations import rsi_l2
    from agent_research.common.llm import resolve_thinking_config
    spec = importlib.util.spec_from_file_location("coach_launcher", ROOT / "scripts/run_harbor_task.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    def resolve():
        return {"name": "openai/fake", "api_key": None, "base_url": None}
    adapter = SimpleNamespace(config={"model": {"max_output_tokens": 4000}}, resolve_model_config=resolve)
    class Captured(Exception):
        pass
    async def create(_job):
        config = yaml.safe_load((tmp_path / "coach_run/mini_swe.override.yaml").read_text())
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
        asyncio.run(rsi_l2.coach_trial(tmp_path, {}, adapter=adapter, settings=protocol(tmp_path)["coach"]))
