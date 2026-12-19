import pytest
import litellm
from agent_research.agents.mini_swe import adapter as mini
from minisweagent.exceptions import TimeExceeded


def timeout():
    return litellm.Timeout(message="test request timed out", model="test", llm_provider="openai")


def test_retry_succeeds_and_passes_request_timeout(monkeypatch):
    calls = []
    response = mini.SmokeModel()._query([])
    def query(self, messages, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) < 3: raise timeout()
        return response
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    monkeypatch.setattr(litellm.cost_calculator, "completion_cost", lambda *args, **k: 1.0)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test", model_kwargs={"timeout": 300, "num_retries": 0}, retry_config={"retries": 3, "min_wait": 0, "max_wait": 0})
    message = model.query([])
    assert message["extra"]["actions"]
    assert calls == [300, 300, 300]
    assert model.serialize()["info"]["request_attempts"] == 3
    assert [e["status"] for e in model.serialize()["info"]["request_events"]] == ["Timeout", "Timeout", "success"]


def test_exhaustion_is_not_retried_by_upstream_again(monkeypatch):
    calls = []
    def query(self, messages, **kwargs):
        calls.append(1)
        raise timeout()
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test", retry_config={"retries": 3, "min_wait": 0, "max_wait": 0})
    with pytest.raises(litellm.Timeout): model.query([])
    assert len(calls) == 3


def test_request_is_clamped_to_remaining_task_budget(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(mini.time, "monotonic", lambda: now[0])
    timeouts = []
    response = mini.SmokeModel()._query([])
    def query(self, messages, **kwargs):
        timeouts.append(kwargs["timeout"])
        return response
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test", model_kwargs={"timeout": 300}, wall_time_limit=20)
    model._query([])
    assert timeouts == [20]
    now[0] = 121
    with pytest.raises(TimeExceeded): model._query([])
    assert len(timeouts) == 1


def test_per_request_limit_caps_retries_and_wait_clamps(monkeypatch):
    from agent_research.common import llm
    now = [100.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: now[0])
    policy = llm.RequestPolicy({"retries": 5, "min_wait": 0, "max_wait": 0}, per_request_limit=10)
    timeouts = []
    def send(seconds):
        timeouts.append(seconds)
        now[0] += 6
        raise timeout()
    with pytest.raises(llm.DeadlineExceeded, match="per-request"):
        policy.call(send, 300)
    assert timeouts == [10, 4]


def test_permanent_errors_are_not_retried(monkeypatch):
    calls=[]
    def query(self, messages, **kwargs):
        calls.append(1)
        raise litellm.AuthenticationError(message="test", model="test", llm_provider="openai")
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test")
    with pytest.raises(litellm.AuthenticationError): model.query([])
    assert len(calls) == 1


@pytest.mark.parametrize("settings", [{"request_timeout": 0}, {"request_timeout": float("inf")}, {"retry": {"retries": 0}}, {"retry": {"min_wait": 20, "max_wait": 10}}])
def test_invalid_request_configuration_is_rejected(settings):
    agent = mini.MiniSweAdapter.__new__(mini.MiniSweAdapter)
    agent.config = {"model": settings}
    with pytest.raises(ValueError): agent.resolve_request_config()


def test_chat_transport_applies_declared_output_cap_on_every_provider(monkeypatch):
    from agent_research.common.llm import ChatTransport
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs) or "response")
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    for name in ("openai/test", "anthropic/test"):
        transport = ChatTransport(model_name=name, max_output_tokens=4000, cost_tracking="ignore_errors")
        assert transport.request([{"role": "user", "content": "task"}], tools=tools) == "response"
        assert calls[-1]["max_tokens"] == 4000 and calls[-1]["tools"] == tools
    # Summary-style calls keep their own explicit cap and carry no tools.
    transport = ChatTransport(model_name="openai/test", max_output_tokens=4000, cost_tracking="ignore_errors")
    transport.request([{"role": "user", "content": "summarize"}], tools=None, max_tokens=1200)
    assert calls[-1]["max_tokens"] == 1200 and "tools" not in calls[-1] and "tool_choice" not in calls[-1]
    # An undeclared cap sends nothing.
    ChatTransport(model_name="openai/test", cost_tracking="ignore_errors").request([], tools=tools)
    assert "max_tokens" not in calls[-1]


def test_plain_mini_applies_declared_output_cap(monkeypatch):
    calls = []
    response = mini.SmokeModel()._query([])
    def query(self, messages, **kwargs):
        calls.append(kwargs)
        return response
    monkeypatch.setattr(mini.LitellmModel, "_query", query)
    model = mini.CredentialSafeLitellmModel(model_name="openai/test", max_output_tokens=4000, cost_tracking="ignore_errors")
    model.query([])
    assert calls[-1]["max_tokens"] == 4000
    uncapped = mini.CredentialSafeLitellmModel(model_name="openai/test", cost_tracking="ignore_errors")
    uncapped.query([])
    assert "max_tokens" not in calls[-1]
