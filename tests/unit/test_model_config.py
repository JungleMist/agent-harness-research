import json
import yaml
import pytest
from agent_research.agents.mini_swe import adapter as mini


def config(tmp_path, monkeypatch, model):
    monkeypatch.setattr(mini, "load_dotenv", lambda *a, **k: None)
    for key in ("AGENT_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"agent": {"system_template": "test", "instance_template": "{{ task }}"},
                                    "environment": {"timeout": 60}, "model": model}))
    return mini.MiniSweAdapter(path)


def test_yaml_priority_and_cli_name_override(tmp_path, monkeypatch):
    agent = config(tmp_path, monkeypatch, {"name": "openai/yaml", "base_url": "https://yaml.invalid/v1", "api_key": "yaml-secret"})
    monkeypatch.setenv("AGENT_MODEL", "openai/env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
    assert agent.resolve_model_config() == {"name": "openai/yaml", "base_url": "https://yaml.invalid/v1", "api_key": "yaml-secret"}
    assert agent.resolve_model_config("openai/cli")["name"] == "openai/cli"


def test_fieldwise_fallback_and_env_references(tmp_path, monkeypatch):
    agent = config(tmp_path, monkeypatch, {"name": "openai/yaml", "base_url": " ", "api_key": "${MY_TEST_KEY}"})
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fallback-key")
    assert agent.resolve_model_config()["api_key"] == "fallback-key"
    monkeypatch.setenv("MY_TEST_KEY", "reference-key")
    assert agent.resolve_model_config() == {"name": "openai/yaml", "base_url": "https://env.invalid/v1", "api_key": "reference-key"}


def test_missing_name_and_bad_model_config(tmp_path, monkeypatch):
    agent = config(tmp_path, monkeypatch, {})
    with pytest.raises(ValueError, match="model.name"): agent.resolve_model_config()
    monkeypatch.setenv("AGENT_MODEL", "openai/fallback")
    assert agent.resolve_model_config()["name"] == "openai/fallback"
    agent.config["model"] = {"api_key": 123}
    with pytest.raises(ValueError, match="string or null"): agent.resolve_model_config()


def test_dotenv_supplies_missing_fields(tmp_path, monkeypatch):
    agent = config(tmp_path, monkeypatch, {"name": "openai/yaml"})
    (tmp_path / ".env").write_text("AGENT_MODEL=openai/dotenv\nOPENAI_BASE_URL=https://dotenv.invalid/v1\nOPENAI_API_KEY=dotenv-secret\n")
    from dotenv import load_dotenv
    monkeypatch.setattr(mini, "ROOT", tmp_path)
    monkeypatch.setattr(mini, "load_dotenv", load_dotenv)
    agent = mini.MiniSweAdapter(tmp_path / "config.yaml")
    assert agent.resolve_model_config() == {"name": "openai/yaml", "base_url": "https://dotenv.invalid/v1", "api_key": "dotenv-secret"}


def test_api_key_is_transient_not_serialized(monkeypatch):
    captured = {}
    def query(self, messages, **kwargs):
        captured.update(kwargs)
        return "response"
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test", model_kwargs={"timeout": 30}, api_key="unique-secret-sentinel")
    assert model._query([]) == "response"
    assert captured["api_key"] == "unique-secret-sentinel"
    assert "unique-secret-sentinel" not in json.dumps(model.serialize())
