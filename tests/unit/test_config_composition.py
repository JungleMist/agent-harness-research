import itertools
import json
from pathlib import Path

import pytest
import yaml

from agent_research.common.config import compose_config
from agent_research.agents.mini_swe.adapter import MiniSweAdapter, SMOKE_TASK


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def profiles(root, suffix="one"):
    a = put(root / f"agent-{suffix}.yaml", {"agent": {"step_limit": 8, "cost_limit": 0,
        "wall_time_limit_seconds": 60}, "environment": {"timeout": 19}})
    m = put(root / f"model-{suffix}.yaml", {"model": {"name": f"openai/{suffix}",
        "base_url": "http://localhost/v1", "request_timeout": 47}})
    p = put(root / f"prompt-{suffix}.yaml", {"prompts": {"system_template": f"system-{suffix}",
        "instance_template": "Selected task: {{ task }}"}})
    return a, m, p


def test_independent_profiles_combine_without_mutating_inputs(tmp_path):
    one, two = profiles(tmp_path, "one"), profiles(tmp_path, "two")
    originals = {p: p.read_bytes() for p in one + two}
    for ai, mi, pi in itertools.product(range(2), repeat=3):
        selected = (one, two)
        a, m, p = selected[ai][0], selected[mi][1], selected[pi][2]
        config, sources = compose_config(a, m, p)
        assert config["agent"]["system_template"] == f"system-{('one', 'two')[pi]}"
        assert config["model"]["name"] == f"openai/{('one', 'two')[mi]}"
        assert config["agent"]["command_timeout_seconds"] == 19 and "environment" not in config
        assert [sources[key]["path"] for key in ("agent", "model", "prompts")] == list(map(str, (a,m,p)))
        config["agent"]["step_limit"] = 999
        assert compose_config(a,m,p)[0]["agent"]["step_limit"] == 8
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_selected_model_replaces_legacy_transport_and_prompt_wins(tmp_path, monkeypatch):
    a,m,p = profiles(tmp_path)
    legacy = yaml.safe_load(a.read_text())
    legacy["agent"].update(system_template="old", instance_template="old")
    legacy["model"] = {"name":"old", "base_url":"https://old.invalid", "api_key":"old-secret"}
    put(a,legacy)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    agent = MiniSweAdapter(a, model_config_path=m, prompt_config_path=p)
    assert agent.resolve_model_config()["name"] == "openai/one"
    assert agent.resolve_model_config()["base_url"] == "http://localhost/v1"
    assert agent.resolve_model_config()["api_key"] == "env-key"
    assert agent.config["agent"]["system_template"] == "system-one"
    assert "old-secret" not in json.dumps(agent.config_sources)


def test_selected_prompts_reach_real_upstream_loop(tmp_path):
    a,m,p = profiles(tmp_path)
    agent = MiniSweAdapter(a, model_config_path=m, prompt_config_path=p)
    result,data = agent.run(SMOKE_TASK, workdir=tmp_path, output=tmp_path/"trace.json", smoke=True)
    assert result["exit_status"] == "Submitted"
    assert data["messages"][0]["content"] == "system-one"
    assert data["messages"][1]["content"] == "Selected task: " + SMOKE_TASK
    assert data["info"]["config_sources"]["prompts"]["path"] == str(p)
    assert (tmp_path/"smoke.txt").read_text() == "harbor-mini-ok\n"


@pytest.mark.parametrize("part,data,match", [
    ("model", {"model": [], "agent": {}}, "model mapping"),
    ("prompt", {"prompts": {"system_template":"only-one"}}, "exactly"),
    ("prompt", {"prompts": {"system_template":"{{ broken", "instance_template":"{{ task }}"}}, "Invalid prompts"),
    ("agent", {"agent": {}, "environment": [], "unrelated": {}}, "requires agent"),
])
def test_invalid_explicit_profile_is_not_silently_ignored(tmp_path,part,data,match):
    paths=list(profiles(tmp_path))
    index={"agent":0,"model":1,"prompt":2}[part]
    put(paths[index],data)
    with pytest.raises(ValueError,match=match): compose_config(*paths)


def test_missing_explicit_profile_does_not_fall_back_to_defaults(tmp_path):
    a,m,p=profiles(tmp_path)
    with pytest.raises(FileNotFoundError): compose_config(a,tmp_path/"missing.yaml",p)
