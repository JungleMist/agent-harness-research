"""Sampling must reach API requests, not just appear in model YAML metadata."""
import json
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
import yaml

from agent_research.agents.registry import load_adapter
from agent_research.common.config import compose_config
from agent_research.common.config_snapshot import save_batch_snapshot
from agent_research.common.llm import resolve_sampling_config
from agent_research.common.paths import ROOT
from agent_research.common.smoke import scripted_response


class Executor:
    config = SimpleNamespace(cwd="/workspace", timeout=10)

    def get_template_vars(self, **kwargs):
        return {"cwd": self.config.cwd, **kwargs}

    def serialize(self):
        return {"info": {}}

    def execute(self, action, cwd="", *, timeout=None):
        return {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0, "exception_info": ""}


@pytest.mark.parametrize("harness", ["mini_swe", "micro"])
@pytest.mark.parametrize("variant", ["plain", "bash_only", "spreadsheet"])
@pytest.mark.parametrize("sampling", [{}, {"temperature": 0.4, "top_p": 0.75},
                                      {"temperature": 0.4, "top_p": 0.75, "top_k": 20}])
def test_sampling_reaches_all_harness_requests_and_serialized_config(tmp_path, monkeypatch, harness, variant, sampling):
    profiles = {"plain": "mini_swe_harbor", "bash_only": "mini_swe", "spreadsheet": "spreadsheetbench_swe"}
    config, _ = compose_config(ROOT / "configs/agents" / f"{profiles[variant]}.yaml")
    config["harness"] = {"name": harness}
    config["model"] = {"name": "openai/sampling-test", "cost_tracking": "ignore_errors",
                       "max_input_tokens": 256000, "max_output_tokens": 4000, **sampling}
    config["agent"]["step_limit"] = 2
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    calls = []
    def complete(**kwargs):
        calls.append(kwargs)
        return scripted_response(kwargs["model"], call=("bash", {"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"}),
                                 call_id="sampling-test", content="Done")
    monkeypatch.setattr(litellm, "completion", complete)
    monkeypatch.setattr(litellm.cost_calculator, "completion_cost", lambda *a, **k: 1.0)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = load_adapter(path)
    task = "Repair workbook.\nInput workbook: `/input.xlsx`.\nSave the completed workbook to `/output/result.xlsx`.\n"
    result, data = adapter.run(task, workdir=tmp_path, output=tmp_path / "trace.json", executor=Executor())
    assert result["exit_status"] == "Submitted"
    expected = {"temperature": 0, "top_p": 1} | sampling
    assert calls
    for key, value in expected.items():
        assert calls[0][key] == value
        assert adapter.config["model"][key] == value
        assert f'"{key}": {value}' in json.dumps(data)


def test_summary_requests_keep_sampling_and_explicit_summary_cap(monkeypatch):
    from agent_research.agents.mini_swe.adapter import MiniSweAdapter
    from agent_research.agents.mini_swe.extensions import ComposedModel
    from agent_research.common.config import extension_options
    from agent_research.common.llm import ChatTransport
    adapter = MiniSweAdapter(ROOT / "configs/agents/spreadsheetbench_swe.yaml")
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs) or "response")
    options = {"temperature": 0.25, "top_p": 0.9}
    model = ComposedModel(context_options=extension_options(adapter.config, "context_management"), ssb_tools=True,
        prompts=adapter.config["prompts"], max_input_tokens=256000, max_output_tokens=4000,
        model_name="openai/test", model_kwargs=options, cost_tracking="ignore_errors")
    model._request([], _summary=True, max_tokens=1200)
    ChatTransport(model_name="openai/test", model_kwargs=options, max_output_tokens=4000).request([], max_tokens=1200)
    for call in calls:
        assert {key: call[key] for key in options} == options
        assert call["max_tokens"] == 1200 and "tools" not in call


def test_model_profiles_and_snapshot_keep_sampling(tmp_path):
    for path in (ROOT / "configs/models").glob("*.yaml"):
        model = yaml.safe_load(path.read_text())["model"]
        assert model["temperature"] == 0 and model["top_p"] == 1
    config, _ = compose_config(ROOT / "configs/agents/mini_swe_harbor.yaml")
    config["model"].update(temperature=0.6, top_p=0.8)
    path, _ = save_batch_snapshot(config, tmp_path, model="openai/test", steps=2, wall=30, command_timeout=10,
                                 resolved={"name": "openai/test", "base_url": None, "api_key": None})
    config["model"].update(temperature=0, top_p=1)
    loaded, _ = compose_config(path)
    assert loaded["model"]["temperature"] == 0.6 and loaded["model"]["top_p"] == 0.8


@pytest.mark.parametrize("settings", [{"temperature": None}, {"temperature": True}, {"temperature": -1},
    {"temperature": float("nan")}, {"temperature": 3}, {"top_p": "1"}, {"top_p": 1.1}, {"top_p": False},
    {"top_k": None}, {"top_k": -2}, {"top_k": 1.5}, {"top_k": True}, {"top_k": "20"}])
def test_invalid_sampling_is_rejected(settings):
    with pytest.raises(ValueError, match="model\\."):
        resolve_sampling_config(settings)


def test_top_k_is_optional():
    assert "top_k" not in resolve_sampling_config({})
    assert resolve_sampling_config({"top_k": 0})["top_k"] == 0
    assert resolve_sampling_config({"top_k": 50})["top_k"] == 50


def test_thinking_default_sends_no_parameter():
    from agent_research.common.llm import resolve_thinking_config
    assert resolve_thinking_config() == {}
    assert resolve_thinking_config({}) == {}
    assert resolve_thinking_config({"thinking": True}) == {}
    assert resolve_thinking_config({"thinking": None}) == {}


def test_thinking_false_disables_reasoning_via_extra_body():
    from agent_research.common.llm import resolve_thinking_config
    assert resolve_thinking_config({"thinking": False}) == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def test_thinking_style_deepseek_switches_with_the_native_thinking_object():
    from agent_research.common.llm import resolve_model_config, resolve_thinking_config
    style = {"thinking_style": "deepseek"}
    assert resolve_thinking_config({**style, "thinking": True}) == {}  # the endpoint default
    assert resolve_thinking_config({**style, "thinking": False}) == {"extra_body": {"thinking": {"type": "disabled"}}}
    assert resolve_thinking_config({**style, "enable_thinking": True}) == {"extra_body": {"thinking": {"type": "enabled"}}}
    assert resolve_thinking_config({**style, "enable_thinking": False}) == {"extra_body": {"thinking": {"type": "disabled"}}}
    with pytest.raises(ValueError, match="thinking_token_budget"):
        resolve_thinking_config({**style, "enable_thinking": True, "thinking_token_budget": 2048})
    with pytest.raises(ValueError, match="thinking_style"):
        resolve_thinking_config({"thinking_style": "anthropic"})
    with pytest.raises(ValueError, match="thinking_style"):
        resolve_model_config({"name": "openai/x", "thinking_style": "anthropic"})


def test_invalid_thinking_is_rejected():
    from agent_research.common.llm import resolve_thinking_config
    for value in (0, 1, "true", "false"):
        with pytest.raises(ValueError, match="model\\.thinking"):
            resolve_thinking_config({"thinking": value})


def test_model_config_rejects_non_boolean_thinking(tmp_path, monkeypatch):
    from agent_research.agents.mini_swe import adapter as mini
    monkeypatch.setattr(mini, "load_dotenv", lambda *a, **k: None)
    for key in ("AGENT_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"agent": {"system_template": "t", "instance_template": "{{ task }}"},
                                    "environment": {"timeout": 60},
                                    "model": {"name": "openai/yaml", "thinking": "off"}}))
    agent = mini.MiniSweAdapter(path)
    with pytest.raises(ValueError, match="thinking"):
        agent.resolve_model_config()
