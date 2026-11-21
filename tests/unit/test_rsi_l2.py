import asyncio
import json
from types import SimpleNamespace

import pytest
from jinja2 import Template

from agent_research.optimizations import rsi_l2


def pack():
    return {"schema_version": 1, "engineering_smoke": False, "round": 2, "max_lessons": 2,
            "evidence_categories": {"r2:t:1": "Debugging"},
            "lessons": [{"condition": "saving", "action": "check the target file",
                         "category": "Debugging", "evidence_ids": ["r2:t:1"]}]}


def test_compile_replaces_lessons_and_removes_block(tmp_path):
    previous = {"evidence_categories": {"r1:t:1": "Debugging"}, "blocks": {
        "inspection_guidance": {"text": "previous", "evidence_ids": ["r1:t:1"]}}}
    state = rsi_l2.compile_candidate({"blocks": {
        "inspection_guidance": None,
        "verification_guidance": {"text": "Check {{ literal }}", "evidence_ids": ["r2:t:1"]}},
        "lessons": []}, pack(), previous)
    assert state["lesson_pack"]["lessons"] == []
    assert set(state["blocks"]) == {"verification_guidance"}
    assert set(previous["blocks"]) == {"inspection_guidance"}
    assert set(state["evidence_categories"]) == {"r2:t:1"}
    (tmp_path / "task.toml").write_text('[metadata]\ncategory="Debugging"')
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    config = {"agent": {"system_template": "base"}, "prompts": {"system_template": "base"}}
    metadata = rsi_l2.apply_state(config, tmp_path, state_path, smoke=False)
    assert metadata["rsi_state"]["blocks"] == ["verification_guidance"]
    assert "Check {{ literal }}" in Template(config["prompts"]["system_template"]).render()


@pytest.mark.parametrize("candidate", [
    {"agent": {"step_limit": 90}},
    {"blocks": {"verification_guidance": {"text": "check", "evidence_ids": ["foreign"]}}},
    {"blocks": {"verification_guidance": {"text": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                                         "evidence_ids": ["r2:t:1"]}}},
])
def test_disallowed_candidate_keeps_l1_and_previous_block(tmp_path, monkeypatch, candidate):
    initial = pack()
    l1 = tmp_path / "lessons.json"
    l1.write_text(json.dumps(initial))
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps({"evidence_categories": {"r1:t:1": None},
                                  "blocks": {"inspection_guidance": {"text": "prior",
                                                                     "evidence_ids": ["r1:t:1"]}}}))
    (tmp_path / "corpus.json").write_text("{}")
    (tmp_path / "observations.json").write_text('{"calls":[]}')
    proposed = tmp_path / "candidate.json"
    proposed.write_text(json.dumps(candidate))

    async def coach(*args, **kwargs):
        return proposed

    monkeypatch.setattr(rsi_l2, "coach_trial", coach)
    output = asyncio.run(rsi_l2.evolve_l2(tmp_path, l1, parent, adapter=None, settings={}, smoke=False))
    assert json.loads((tmp_path / "l2_decision.json").read_text())["status"] == "rejected"
    state = json.loads(output.read_text())
    assert state["lesson_pack"]["lessons"] == initial["lessons"]
    assert state["blocks"]["inspection_guidance"]["text"] == "prior"


def test_coach_inherits_resolved_model_without_serializing_key(tmp_path, monkeypatch):
    adapter = SimpleNamespace(config={"model": {"temperature": 0.3, "api_key": "secret"}},
                              resolve_model_config=lambda: {"name": "openai/local", "base_url": "http://localhost/v1",
                                                            "api_key": "secret"})

    async def spawn(*command, **options):
        import yaml
        profile = yaml.safe_load((tmp_path / "coach_model.yaml").read_text())["model"]
        assert profile["api_key"] == "${AGENT_RESEARCH_L2_COACH_KEY}"
        assert options["env"]["AGENT_RESEARCH_L2_COACH_KEY"] == "secret"
        assert profile["base_url"] == "http://localhost/v1" and profile["temperature"] == 0.3
        trial = tmp_path / "coach_run/jobs/job/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text('{"verifier_result":{"rewards":{"reward":1}}}')
        async def wait():
            return 0
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    candidate = asyncio.run(rsi_l2.coach_trial(tmp_path, {}, adapter=adapter,
                            settings={"steps": 1, "wall_seconds": 30, "command_timeout": 10}))
    assert candidate.name == "candidate.json"


def test_coach_failure_degrades_to_l1_only_state(tmp_path, monkeypatch):
    l1 = tmp_path / "lessons.json"
    l1.write_text(json.dumps(pack()))
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps({"evidence_categories": {"r1:t:1": "Debugging"},
                                  "blocks": {"inspection_guidance": {"text": "prior",
                                                                     "evidence_ids": ["r1:t:1"]}}}))
    (tmp_path / "corpus.json").write_text("{}")
    (tmp_path / "observations.json").write_text('{"calls":[]}')

    async def coach(*args, **kwargs):
        raise RuntimeError("L2 coach trial failed; see coach_launcher.log")

    monkeypatch.setattr(rsi_l2, "coach_trial", coach)
    output = asyncio.run(rsi_l2.evolve_l2(tmp_path, l1, parent, adapter=None,
                                          settings={"steps": 1, "wall_seconds": 30,
                                                    "command_timeout": 10, "thinking": True}, smoke=False))
    decision = json.loads((tmp_path / "l2_decision.json").read_text())
    assert decision["status"] == "coach_failed_l1_only"
    assert "coach_launcher.log" in decision["reason"]
    assert decision["state_sha256"]
    state = json.loads(output.read_text())
    assert state["lesson_pack"]["lessons"] == pack()["lessons"]
    assert state["blocks"]["inspection_guidance"]["text"] == "prior"


def test_coach_trial_injects_thinking_flag(tmp_path, monkeypatch):
    import yaml

    adapter = SimpleNamespace(config={"model": {"temperature": 0.3, "api_key": None}},
                              resolve_model_config=lambda: {"name": "openai/local", "base_url": None,
                                                            "api_key": None})

    async def spawn(*command, **options):
        profile = yaml.safe_load((tmp_path / "coach_model.yaml").read_text())["model"]
        assert profile["enable_thinking"] is False
        trial = tmp_path / "coach_run/jobs/job/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text('{"verifier_result":{"rewards":{"reward":1}}}')
        async def wait():
            return 0
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    settings = {"steps": 1, "wall_seconds": 30, "command_timeout": 10, "thinking": False}
    asyncio.run(rsi_l2.coach_trial(tmp_path, {}, adapter=adapter, settings=settings))


def test_coach_trial_explicitly_enables_thinking(tmp_path, monkeypatch):
    import yaml

    adapter = SimpleNamespace(config={"model": {"temperature": 0.3, "api_key": None}},
                              resolve_model_config=lambda: {"name": "openai/local", "base_url": None,
                                                            "api_key": None})

    async def spawn(*command, **options):
        profile = yaml.safe_load((tmp_path / "coach_model.yaml").read_text())["model"]
        assert profile["enable_thinking"] is True
        trial = tmp_path / "coach_run/jobs/job/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text('{"verifier_result":{"rewards":{"reward":1}}}')
        async def wait():
            return 0
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    settings = {"steps": 1, "wall_seconds": 30, "command_timeout": 10, "thinking": True}
    asyncio.run(rsi_l2.coach_trial(tmp_path, {}, adapter=adapter, settings=settings))


@pytest.mark.parametrize("nested", [False, True])
def test_standalone_verifier_matches_host_candidate_validation(tmp_path, nested):
    import subprocess
    import sys
    from agent_research.optimizations import rsi_schema

    candidate = tmp_path / "candidate.json"
    evidence = tmp_path / "evidence.json"
    reward = tmp_path / "reward.txt"
    block = {"text": "check sheet", "evidence_ids": ["r2:t:1"]}
    payload = {"blocks": {"inspection_guidance": {"rule": block} if nested else block}}
    candidate.write_text(json.dumps(payload))
    lessons = pack()
    evidence.write_text(json.dumps({"l1_pack": lessons, "current_blocks": {},
                                   "evidence_categories": lessons["evidence_categories"]}))
    result = subprocess.run([sys.executable, "-I", rsi_schema.__file__, str(candidate),
                             str(evidence), str(reward)], capture_output=True, text=True, check=True)
    if nested:
        with pytest.raises(ValueError, match=r"blocks\.inspection_guidance"):
            rsi_l2.compile_candidate(payload, lessons, {})
        assert reward.read_text().strip() == "0"
        assert "blocks.inspection_guidance" in result.stderr
    else:
        assert rsi_l2.compile_candidate(payload, lessons, {})["blocks"]
        assert reward.read_text().strip() == "1"


def setup_round(directory):
    l1 = directory / "lessons.json"
    rsi_l2.write_json(l1, pack())
    rsi_l2.write_json(directory / "observations.json", {"calls": []})
    rsi_l2.write_json(directory / "corpus.json", {"selected": []})
    return l1


@pytest.mark.parametrize("thinking,inherited,override,n,expected", [
    (True, 0.7, None, None, 3), (False, 0.7, None, 3, 1), (True, 0, None, None, 1),
    (True, 0, 0.7, 2, 2), (True, 0.7, 0, 2, 1), (True, 0.7, None, 1, 1)])
def test_candidate_count(tmp_path, thinking, inherited, override, n, expected):
    adapter = SimpleNamespace(config={"model": {"temperature": inherited}})
    settings = {"thinking": thinking, "wall_seconds": 20}
    if n is not None:
        settings["best_of_n"] = n
    if override is not None:
        settings["temperature"] = override
    asyncio.run(rsi_l2.evolve_l2(tmp_path, setup_round(tmp_path), None, adapter=adapter,
                                 settings=settings, smoke=True))
    decision = rsi_l2.read_json(tmp_path / "l2_decision.json")
    assert len(decision["candidates"]) == decision["effective_n"] == expected
    assert ("judge" in decision) == (expected > 1)
    assert adapter.config["model"] == {"temperature": inherited}


def test_resume_candidates_and_decision(tmp_path, monkeypatch):
    from agent_research.optimizations import rsi_selection
    from collections import Counter
    calls = Counter()
    requests = []
    adapter = SimpleNamespace(config={"model": {"temperature": .4}},
        resolve_model_config=lambda: {"name": "test", "base_url": "local", "api_key": None},
        resolve_request_config=lambda: {"request_timeout": 1, "retry": {}})
    class FakeTransport:
        def __init__(self, **kwargs):
            assert kwargs["model_kwargs"]["temperature"] == 0
        def request(self, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            opts = payload["candidates"]
            assert "observations" not in payload and all(name.startswith("option_") for name in opts)
            chosen = next(name for name, diff in opts.items() if diff == {})
            requests.append(chosen)
            content = json.dumps({"candidate_id": chosen, "reason": "No change warranted"})
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop",
                message=SimpleNamespace(content=content))])
    async def coach(directory, *args, **kwargs):
        i = int(directory.parent.name)
        calls[i] += 1
        if i == 2:
            raise RuntimeError("timeout")
        if i == 3 and calls[i] == 1:
            raise KeyboardInterrupt()
        path = directory / "candidate.json"
        rsi_l2.write_json(path, {} if i == 1 else {"lessons": []})
        return path
    monkeypatch.setattr(rsi_selection, "ChatTransport", FakeTransport)
    monkeypatch.setattr(rsi_l2, "coach_trial", coach)
    l1 = setup_round(tmp_path)
    def run():
        return asyncio.run(rsi_l2.evolve_l2(tmp_path, l1, None, adapter=adapter,
                            settings={"thinking": True, "wall_seconds": 10}, smoke=False))
    with pytest.raises(KeyboardInterrupt):
        run()
    original = rsi_l2.write_json
    def interrupt(path, data):
        if path.name == "state.json":
            raise KeyboardInterrupt()
        original(path, data)
    monkeypatch.setattr(rsi_l2, "write_json", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run()
    monkeypatch.setattr(rsi_l2, "write_json", original)
    run()
    decision = rsi_l2.read_json(tmp_path / "l2_decision.json")
    assert decision["selected_id"] == "001" and decision["status"] == "no_update"
    assert calls == {1: 1, 2: 1, 3: 2} and len(requests) == 1


@pytest.mark.parametrize("invalid", [True,False])
def test_duplicates_and_rejected_candidates(tmp_path, monkeypatch, invalid):
    async def coach(directory, *args, **kwargs):
        path = directory / "candidate.json"
        rsi_l2.write_json(path, {"invalid": True} if invalid or directory.parent.name == "002" else {})
        return path
    monkeypatch.setattr(rsi_l2, "coach_trial", coach)
    asyncio.run(rsi_l2.evolve_l2(tmp_path, setup_round(tmp_path), None, adapter=None,
                settings={"thinking": True, "temperature": .5}, smoke=False))
    decision = rsi_l2.read_json(tmp_path / "l2_decision.json")
    assert decision["status"] == ("rejected" if invalid else "no_update")
    assert len(decision["candidates"]) == 3 and "judge" not in decision


def test_judge_invalid_twice_falls_back(tmp_path, monkeypatch):
    from agent_research.optimizations import rsi_selection
    class Transport:
        def __init__(self, **kwargs):
            pass
        def request(self, *args, **kwargs):
            return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 7}),
                choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content='{"candidate_id":"absent","reason":"x"}'))])
    adapter = SimpleNamespace(config={"model": {}},
        resolve_model_config=lambda: {"name": "test", "base_url": "local", "api_key": None},
        resolve_request_config=lambda: {"request_timeout": 1, "retry": {}})
    async def coach(directory, *args, **kwargs):
        path = directory / "candidate.json"
        rsi_l2.write_json(path, {"lessons": []} if directory.parent.name == "001" else {})
        return path
    monkeypatch.setattr(rsi_selection, "ChatTransport", Transport)
    monkeypatch.setattr(rsi_l2, "coach_trial", coach)
    state = asyncio.run(rsi_l2.evolve_l2(tmp_path, setup_round(tmp_path), None, adapter=adapter,
        settings={"thinking": True, "temperature": .7, "wall_seconds": 1}, smoke=False))
    decision = rsi_l2.read_json(tmp_path / "l2_decision.json")
    assert decision["status"] == "judge_failed_l1_only"
    assert [c["usage"]["total_tokens"] for c in decision["judge"]["calls"]] == [7, 7]
    assert rsi_l2.read_json(state)["lesson_pack"]["lessons"] == pack()["lessons"]


@pytest.mark.parametrize("enabled", [True, False])
def test_harbor_snapshot_passes_coach_request_fields(tmp_path, monkeypatch, enabled):
    import importlib.util
    import yaml
    from agent_research.common.paths import ROOT
    from agent_research.common.llm import resolve_thinking_config, resolve_sampling_config
    spec = importlib.util.spec_from_file_location("harbor_task", ROOT / "scripts/run_harbor_task.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"model": {"name": "openai/test", "base_url": "http://localhost/v1",
                                               "enable_thinking": enabled, "temperature": .7}}))
    class StopBeforeHarbor(Exception):
        pass
    async def create(config):
        snapshot = yaml.safe_load((tmp_path / "out/mini_swe.override.yaml").read_text())["model"]
        assert resolve_thinking_config(snapshot)["extra_body"]["chat_template_kwargs"]["enable_thinking"] is enabled
        assert resolve_sampling_config(snapshot)["temperature"] == .7
        raise StopBeforeHarbor()
    monkeypatch.setattr(launcher.Job, "create", create)
    with pytest.raises(StopBeforeHarbor):
        asyncio.run(launcher.run(ROOT/"datasets/mini-dataset/debugging-01-01", tmp_path/"out", "openai/test",
                                 1, 10, 5, model_config=path))
