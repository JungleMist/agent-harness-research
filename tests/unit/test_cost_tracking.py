import json
import pytest
import yaml
from agent_research.agents.mini_swe import adapter as mini


def configured(tmp_path, monkeypatch, policy=None):
    monkeypatch.setattr(mini, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("MSWEA_COST_TRACKING", raising=False)
    model = {"name": "openai/unregistered-local-model", "base_url": "http://127.0.0.1:8000/v1"}
    if policy: model["cost_tracking"] = policy
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": model, "agent": {"system_template": "bash", "instance_template": "{{ task }}", "step_limit": 8}, "environment": {"timeout": 60}}))
    return mini.MiniSweAdapter(path)


def test_auto_is_local_only_and_policy_is_explicit(tmp_path, monkeypatch):
    agent = configured(tmp_path, monkeypatch)
    for url in ("http://127.0.0.1/v1", "http://localhost/v1", "http://10.0.0.2/v1"):
        assert agent.resolve_cost_tracking(url) == "ignore_errors"
    assert agent.resolve_cost_tracking("https://api.example.com/v1") == "default"
    assert agent.resolve_cost_tracking(None) == "default"
    agent.config["model"]["cost_tracking"] = "default"
    assert agent.resolve_cost_tracking("http://localhost") == "default"
    agent.config["model"]["cost_tracking"] = "invalid"
    with pytest.raises(ValueError): agent.resolve_cost_tracking(None)


def test_missing_price_does_not_abort_real_agent_loop(tmp_path, monkeypatch):
    agent = configured(tmp_path, monkeypatch)
    stub = mini.SmokeModel()
    monkeypatch.setattr(mini.CredentialSafeLitellmModel, "_query", lambda self, messages, **kwargs: stub._query(messages, **kwargs))
    def unmapped(*args, **kwargs): raise ValueError("model is not mapped")
    import litellm
    monkeypatch.setattr(litellm.cost_calculator, "completion_cost", unmapped)
    result, data = agent.run(mini.SMOKE_TASK, workdir=tmp_path, output=tmp_path / "trajectory.json")
    assert result["exit_status"] == "Submitted"
    assert data["info"]["model_stats"]["api_calls"] == 3
    assert data["info"]["cost_estimate_available"] is False
    assert data["info"]["config"]["model"]["cost_tracking"] == "ignore_errors"
    assert (tmp_path / "smoke.txt").read_text() == "harbor-mini-ok\n"


def test_strict_policy_still_raises_for_missing_price(monkeypatch):
    import litellm
    def unmapped(*args, **kwargs): raise ValueError("model is not mapped")
    monkeypatch.setattr(litellm.cost_calculator, "completion_cost", unmapped)
    model = mini.CredentialSafeLitellmModel(model_name="openai/unregistered", cost_tracking="default")
    with pytest.raises(RuntimeError, match="Error calculating cost"):
        model._calculate_cost(None)
