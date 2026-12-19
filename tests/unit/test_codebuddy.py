import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_research.agents.codebuddy.adapter import ARCHIVE_SHA256, CodeBuddyAdapter
from agent_research.agents.codebuddy.events import BatchLedger
from agent_research.agents.codebuddy.session import Session
from agent_research.agents.registry import load_adapter
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK


def release(ledger, names, start=0, logical_names=None):
    batch = [{"id": str(start + i), "function": {"name": name}} for i, name in enumerate(names)]
    ledger.release(batch, logical_names=logical_names)
    return [c["id"] for c in batch]


def test_batch_counts_in_declaration_order_and_latches():
    ledger = BatchLedger()
    ids = release(ledger, ["Bash"] * 4)
    timeout = {"tool_response": {"exitCode": None, "signal": "SIGTERM", "interrupted": True}}
    complete = {"tool_response": {"exitCode": 0, "interrupted": False}}
    ledger.settle({ids[3]: complete, **dict.fromkeys(reversed(ids[:3]), timeout)})
    assert ledger.timeouts == ids[:3] and ledger.stop and ledger.tools["Bash"] == 4
    with pytest.raises(ValueError):
        ledger.release([])


def test_batch_tracks_logical_names_for_translated_tools():
    ledger = BatchLedger()
    ids = release(ledger, ["Bash", "Bash"], logical_names={"0": "view_xlsx", "1": "submit"})
    timeout = {"tool_response": {"exitCode": None, "signal": "SIGTERM", "interrupted": True}}
    ledger.settle({ids[0]: timeout, ids[1]: {"tool_response": {"exitCode": 0, "interrupted": False}}})
    assert dict(ledger.tools) == {"view_xlsx": 1, "submit": 1}
    assert ledger.timeouts == [ids[0]]


def test_cross_batch_reset_and_non_bash():
    ledger = BatchLedger()
    timeout = {"tool_response": {"signal": "SIGKILL", "interrupted": True}}
    release(ledger, ["Bash", "Read", "Bash", "Bash"])
    ledger.settle({"0": timeout, "1": {}, "2": timeout, "3": {"tool_response": {"exitCode": 2}}})
    assert ledger.consecutive == 0
    release(ledger, ["Bash", "Bash"], 4)
    ledger.settle({"4": timeout, "5": timeout})
    release(ledger, ["Bash"], 6)
    ledger.settle({"6": timeout})
    assert ledger.stop


def test_real_event_fixtures_distinguish_timeout_and_shell_signal():
    base = ROOT / "tests/fixtures/codebuddy/2.109.3"
    for case, count in (("signal", 0), ("timeout_batch", 3)):
        data = json.loads((base / case / "evidence.json").read_text())
        ledger = BatchLedger()
        calls, outcomes = [], {}
        for event in data["events"]:
            for block in event.get("content", []):
                if block["type"] == "tool_use":
                    calls.append({"id": block["id"], "function": {"name": block["name"]}})
                if block["type"] == "tool_result":
                    outcomes[block["tool_use_id"]] = {"tool_response": block["_meta"]["rawResponse"]}
        ledger.release(calls)
        ledger.settle(outcomes)
        assert len(ledger.timeouts) == count
        assert ledger.stop == (count == 3)


@pytest.mark.parametrize("profile", ["codebuddy", "codebuddy_gepa", "codebuddy_gepa_bash", "codebuddy_skillopt"])
def test_select_profiles_from_standard_registry(profile):
    adapter = load_adapter(ROOT / "configs/agents" / (profile + ".yaml"))
    assert adapter.manifest.name == "codebuddy"
    assert "context_management" in [ext["name"] for ext in adapter.config["extensions"]]


def test_session_requires_context_management_and_handles_plain_prompts(tmp_path):
    no_ctx = tmp_path / "no_ctx.yaml"
    no_ctx.write_text(yaml.safe_dump({
        "harness": {"name": "codebuddy"},
        "agent": {"step_limit": 5, "wall_time_limit_seconds": 60, "command_timeout_seconds": 10},
        "extensions": [],
    }))
    adapter = load_adapter(no_ctx, prompt_config=ROOT / "configs/prompts/mini_swe_plain.yaml")
    with pytest.raises(ValueError, match="context_management"):
        Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)

    with_ctx = tmp_path / "with_ctx.yaml"
    with_ctx.write_text(yaml.safe_dump({
        "harness": {"name": "codebuddy"},
        "agent": {"step_limit": 5, "wall_time_limit_seconds": 60, "command_timeout_seconds": 10},
        "extensions": [{"name": "context_management", "last_n_observations": 3}],
    }))
    adapter_ok = load_adapter(with_ctx, prompt_config=ROOT / "configs/prompts/mini_swe_plain.yaml")
    session = Session(adapter_ok, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    assert "system_template" in session.prompts


def test_session_rewrites_unknown_tools_and_bad_ssb_args_and_records_gepa(monkeypatch):
    adapter = load_adapter(ROOT / "configs/agents/codebuddy_gepa_bash.yaml")
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    bash_tool = {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}

    # Turn 1: model emits an unknown tool name and malformed view_xlsx JSON.
    bad_calls = [
        {"id": "c1", "type": "function", "function": {"name": "unknown", "arguments": '{"command": "ls"}'}},
        {"id": "c2", "type": "function", "function": {"name": "view_xlsx", "arguments": "{not-json"}},
    ]
    def fake_response(*args, **kwargs):
        return SimpleNamespace(model_dump=lambda exclude_none=True: {
            "id": "resp-1",
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": bad_calls}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
    monkeypatch.setattr("agent_research.agents.codebuddy.session.scripted_response", fake_response)

    reply = session.request({
        "outcomes": {},
        "request": {"model": "trial", "tools": [bash_tool], "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]},
    })
    sent_calls = reply["response"]["choices"][0]["message"]["tool_calls"]
    assert all(c["function"]["name"] == "Bash" for c in sent_calls)
    assert "exit 2" in json.loads(sent_calls[0]["function"]["arguments"])["command"]
    assert "exit 2" in json.loads(sent_calls[1]["function"]["arguments"])["command"]

    # Turn 2: tool results arrive with list content; GEPA preserves full raw history and injects recovery cleanly.
    reply2_msg = {"role": "assistant", "content": "done"}
    monkeypatch.setattr("agent_research.agents.codebuddy.session.scripted_response",
                        lambda *a, **kw: SimpleNamespace(model_dump=lambda exclude_none=True: {
                            "id": "resp-2", "choices": [{"finish_reason": "stop", "message": reply2_msg}], "usage": {}}))
    session.request({
        "outcomes": {
            "c1": {"tool_response": {"exitCode": 2, "interrupted": False}},
            "c2": {"tool_response": {"exitCode": 2, "interrupted": False}},
        },
        "request": {"model": "trial", "tools": [bash_tool], "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": None, "tool_calls": sent_calls},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "Error: unknown"}]},
            {"role": "tool", "tool_call_id": "c2", "content": "Error: invalid json"},
        ]},
    })
    assert dict(session.ledger.tools) == {"unknown": 1, "view_xlsx": 1}
    assert len(session.gepa.raw) == 5
    log = session.gepa.log[-1]
    assert log["trigger_event"] is None
    assert log["slots"]["format_recovery"]["message_indices"] == [3, 4]
    assert not log["slots"]["tool_error_recovery"]["exposed"]


def test_session_event_timed_out_and_settle_error_no_duplicates():
    adapter = load_adapter(ROOT / "configs/agents/codebuddy.yaml")
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    session.event({
        "type": "user",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "killed",
                                "_meta": {"rawResponse": {"exitCode": None, "interrupted": True, "signal": "SIGTERM"}}}]},
    })
    assert session.messages[-1]["extra"]["timed_out"] is True
    session.ledger.release([{"id": "t1", "function": {"name": "Bash"}}])
    with pytest.raises(ValueError, match="Missing terminal"):
        session.request({
            "outcomes": {},
            "request": {"model": "trial", "tools": [], "messages": [
                {"role": "tool", "tool_call_id": "t1", "content": "killed"},
                {"role": "tool", "tool_call_id": "t2", "content": "extra"},
            ]},
        })
    assert [m["tool_call_id"] for m in session.messages] == ["t1", "t2"]


def test_worker_ignores_non_json_stdout_lines():
    from agent_research.agents.codebuddy.worker import parse_stream_line
    assert parse_stream_line("可能正确编码: gbk", "secret") is None
    assert parse_stream_line('{"type": "assistant", "text": "secret"}', "secret") == {
        "type": "assistant", "text": "[redacted]"}


def test_session_deadline_exceeded_becomes_time_exceeded(monkeypatch):
    from agent_research.agents.base import ExitStatus, StopDecision
    from agent_research.agents.codebuddy.session import MODEL_REQUEST_LIMIT_SECONDS
    from agent_research.common.llm import DeadlineExceeded

    adapter = load_adapter(ROOT / "configs/agents/codebuddy.yaml")
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, False, 5)
    assert session.transport.policy.per_request_limit == MODEL_REQUEST_LIMIT_SECONDS < 600
    monkeypatch.setattr(session, "count", lambda messages: 10)
    def fail(*args, **kwargs):
        raise DeadlineExceeded("TimeExceeded during model request/retry")
    monkeypatch.setattr(session.transport, "request", fail)
    with pytest.raises(StopDecision) as stop:
        session.request({"outcomes": {}, "request": {"model": "trial", "tools": [], "messages": [
            {"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]}})
    assert stop.value.status is ExitStatus.TIME_EXCEEDED


def test_setup_harbor_resolves_archive_validates_arch_and_digest(tmp_path, monkeypatch):
    adapter = load_adapter(ROOT / "configs/agents/codebuddy.yaml")
    bad_archive = tmp_path / "bad.tgz"
    bad_archive.write_bytes(b"corrupt")
    fake_node = tmp_path / "node"
    fake_node.write_bytes(b"node-bin")

    class FakeEnv:
        def __init__(self, arch_output="aarch64\n"):
            self.arch_output = arch_output
            self.uploads = []

        async def _run_docker_compose_command(self, args):
            return SimpleNamespace(stdout="a" * 12 + "\n", stderr="", return_code=0)

        async def exec(self, command, cwd=None, timeout_sec=None):
            if "uname -m" in command:
                return SimpleNamespace(stdout=self.arch_output, stderr="", return_code=0)
            return SimpleNamespace(stdout="", stderr="", return_code=0)

        async def upload_file(self, src, dst):
            self.uploads.append((Path(src), dst))

    monkeypatch.setenv("CODEBUDDY_ARCHIVE", str(bad_archive))
    monkeypatch.setenv("CODEBUDDY_LINUX_NODE", str(fake_node))
    with pytest.raises(RuntimeError, match="Unsupported CodeBuddy container architecture"):
        asyncio.run(adapter.setup_harbor(FakeEnv("mips64\n")))

    with pytest.raises(ValueError, match="digest mismatch"):
        asyncio.run(adapter.setup_harbor(FakeEnv("x86_64\n")))

    monkeypatch.setattr("agent_research.agents.codebuddy.adapter.ARCHIVE_SHA256",
                        hashlib.sha256(bad_archive.read_bytes()).hexdigest())
    env = FakeEnv("aarch64\n")
    asyncio.run(adapter.setup_harbor(env))
    assert adapter.container_command is not None
    assert adapter.container_command[1].endswith("/package/bin/codebuddy")
    assert len(env.uploads) == 3


def test_research_codebuddy_agent_end_to_end_mock(tmp_path, monkeypatch):
    from agent_research.benchmarks.harbor_agent import ResearchCodeBuddyAgent
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Trajectory

    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        "import json, sys\n"
        "spec = json.loads(sys.stdin.readline())\n"
        "req_msg = [{'role': 'system', 'content': spec['system']}, {'role': 'user', 'content': spec['task']}]\n"
        "print(json.dumps({'kind': 'request', 'value': {'outcomes': {}, 'request': {'model': 'trial', 'tools': [{'type': 'function', 'function': {'name': 'Bash'}}], 'messages': req_msg}}}), flush=True)\n"
        "reply = json.loads(sys.stdin.readline())\n"
        "call = reply['response']['choices'][0]['message']['tool_calls'][0]\n"
        "print(json.dumps({'kind': 'event', 'value': {'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': call['id'], 'content': 'ok', '_meta': {'rawResponse': {'exitCode': 0, 'interrupted': False}}}]}}}), flush=True)\n"
        "print(json.dumps({'kind': 'request', 'value': {'outcomes': {call['id']: {'tool_response': {'exitCode': 0, 'interrupted': False}}}, 'request': {'model': 'trial', 'tools': [{'type': 'function', 'function': {'name': 'Bash'}}], 'messages': [*req_msg, reply['response']['choices'][0]['message'], {'role': 'tool', 'tool_call_id': call['id'], 'content': 'ok'}]}}}), flush=True)\n"
        "_ = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'kind': 'event', 'value': {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'done'}}), flush=True)\n"
        "print(json.dumps({'kind': 'done', 'value': {'returncode': 0, 'outcomes': {}}}), flush=True)\n"
    )

    async def fake_setup_harbor(self, environment):
        self.container_command = ([sys.executable, str(fake_worker)], "fake-cli")

    monkeypatch.setattr(CodeBuddyAdapter, "setup_harbor", fake_setup_harbor)
    monkeypatch.setattr("agent_research.agents.codebuddy.session.bash_smoke_commands", lambda task: ["echo hi"])

    class Env:
        async def exec(self, command, cwd=None, timeout_sec=None):
            return SimpleNamespace(stdout="", stderr="", return_code=0)

    async def run():
        agent = ResearchCodeBuddyAgent(logs_dir=tmp_path / "logs", smoke=True)
        context = AgentContext()
        await agent.setup(Env())
        await agent.run(SMOKE_TASK, Env(), context)
        return context

    context = asyncio.run(run())
    assert context.metadata["exit_status"] == "Submitted"
    assert context.metadata["composition"]["harness"] == "codebuddy"
    native = json.loads((tmp_path / "logs/codebuddy.trajectory.json").read_text())
    assert native["trajectory_format"] == "codebuddy-chat-1"
    atif = Trajectory.model_validate_json((tmp_path / "logs/trajectory.json").read_text())
    assert atif.agent.name == "CodeBuddy Code"
    assert atif.extra["observation_metadata"]["status"] == "enriched"
    metrics = json.loads((tmp_path / "logs/metrics.json").read_text())
    assert metrics["tool_calls_by_name"] == {"Bash": 1}



@pytest.mark.parametrize("method", ["gepa", "skillopt"])
def test_codebuddy_template_and_seed_are_independent(method, tmp_path):
    from agent_research.common.config import extension_options
    from agent_research.optimizations.gepa_context.manifest import load_seed_slots
    from agent_research.optimizations.skillopt_context.manifest import load_seed_skill

    base = yaml.safe_load((ROOT / f"configs/agents/codebuddy_{method}.yaml").read_text())
    base["prompt_config"] = str(ROOT / "configs/prompts/codebuddy.yaml")
    base["extensions"][0]["seed_preset"] = "strong"
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump(base))
    cfg = load_adapter(path).config
    assert cfg["prompts"]["instance_template"] == "{{ task }}"
    opt = extension_options(cfg, method + "_context")
    if method == "gepa":
        assert opt["slots"] == load_seed_slots("strong")
    else:
        assert opt["skill_markdown"] == load_seed_skill("strong")


@pytest.mark.parametrize("profile,target", [("codebuddy_gepa", "view"), ("codebuddy_gepa_bash", "first")])
def test_gepa_parallel_reminder_by_call_id(profile, target, monkeypatch):
    adapter = load_adapter(ROOT / f"configs/agents/{profile}.yaml")
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    bash = {"name": "Bash", "parameters": {"properties": {"command": {"type": "string"}}}}
    calls = [
        {"id": "first", "function": {"name": "bash", "arguments": '{"command":"ls"}'}},
        {"id": "view", "function": {"name": "view_xlsx", "arguments": '{"file_path":"a b.xlsx"}'}},
        {"id": "second", "function": {"name": "Bash", "arguments": '{"command":"false"}'}},
    ]
    def scripted(*args, **kwargs):
        message = {"role": "assistant", "tool_calls": calls if session.calls == 1 else []}
        return SimpleNamespace(model_dump=lambda **kw: {"choices": [{"message": message}]})

    monkeypatch.setattr("agent_research.agents.codebuddy.session.scripted_response", scripted)
    history = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    req = {"model": "trial", "messages": history, "tools": [{"type": "function", "function": bash}]}
    frame = {"request": req, "outcomes": {}, "viewer_path": "/tmp/path with spaces/view_xlsx"}
    reply = session.request(frame)
    message = reply["response"]["choices"][0]["message"]
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["Bash"] * 3
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["command"] == "ls"
    assert json.loads(message["tool_calls"][1]["function"]["arguments"])["command"] == (
        "'/tmp/path with spaces/view_xlsx' 'a b.xlsx'"
    )
    history.append(message)
    # Both eligible results are list-valued, out of declaration order and non-final.
    for key in ("view", "first", "second"):
        frame["outcomes"][key] = {"tool_response": {"exitCode": 2 if key == "second" else 0}}
        history.append({"role": "tool", "tool_call_id": key, "content": [{"type": "text", "text": key}]})
    session.request(frame)
    slots = session.gepa.log[-1]["slots"]
    assert slots["turn_state_reminder"]["message_indices"] == [3 if target == "view" else 4]
    assert slots["tool_error_recovery"]["message_indices"] == [5]
    assert not slots["format_recovery"]["exposed"]
    assert "<state_reminder>" not in str(history)
    assert session.messages[2]["tool_calls"][0]["function"]["name"] == "bash"
    session.request(frame)
    assert not session.gepa.log[-1]["slots"]["turn_state_reminder"]["exposed"]


@pytest.mark.parametrize("method", ["gepa", "skillopt"])
def test_codebuddy_native_reflection_and_context_error(method, tmp_path):
    from agent_research.optimizations.gepa_context import runner as gepa
    from agent_research.optimizations.skillopt_context import runner as skillopt
    from scripts.run_gepa_calibration import trial_artifacts

    runner = gepa if method == "gepa" else skillopt
    task = "debugging-01-02"
    trial = tmp_path / "tasks" / task / "jobs/job/trial"
    (trial / "agent").mkdir(parents=True)
    trace = trial / "agent/codebuddy.trajectory.json"
    call = {"function": {"name": "Bash", "arguments": '{"command":"python3 private_script.py"}'}}
    trace.write_text(json.dumps({"messages": [{"role": "assistant", "tool_calls": [call]}]}))
    assert trial_artifacts("ssb2", tmp_path)[2] == [trace]
    item = {"task": task, "status": "completed", "rewards": {"reward": 0}, "metrics": {}}
    args = ROOT / "datasets/mini-dataset", tmp_path, item, "Debugging"
    assert runner.summary_record(*args).actions == ({"tool": "bash", "operations": ["python3"]},)
    (trial / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "ContextWindowExceededError"}}))
    with pytest.raises(RuntimeError, match="Context window exceeded"):
        runner.summary_record(*args)


@pytest.mark.parametrize("placement,role", [("system", "system"), ("instance", "user")])
def test_skillopt_survives_codebuddy_compaction(placement, role, monkeypatch):
    from jinja2 import Template

    adapter = load_adapter(ROOT / "configs/agents/codebuddy_skillopt.yaml")
    adapter.config["extensions"][0]["placement"] = placement
    adapter.config["extensions"][1]["context_compaction"]["recent_steps"] = 1
    adapter.config["model"]["max_input_tokens"] = 1000
    monkeypatch.setattr(Session, "count", lambda self, messages: 100 * len(messages))
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 10)
    messages = [
        {"role": "system", "content": Template(session.prompts["system_template"]).render()},
        {"role": "user", "content": [{"type": "text", "text": Template(
            session.prompts["instance_template"]).render(task="task")}]},
    ]
    for index in range(3):
        call = {"id": str(index), "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}
        messages.extend([{"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": str(index), "content": "tool result"}])
    session.request({"request": {"model": "trial", "messages": messages, "tools": []}, "outcomes": {}})
    assert session.requests[0]["covered_steps"] == 2
    assert len(session.summaries) == 1 and session.calls == 2
    exposure, = session.trajectory()["info"]["skillopt_context"]["exposure_log"]
    assert exposure["roles"] == [role] and exposure["exposed"]
    assert exposure["messages_sha256"] == session.requests[0]["messages_sha256"]


def test_codebuddy_summary_overflow_is_not_silently_dropped(monkeypatch):
    from agent_research.optimizations.context_management import ContextWindowExceededError

    adapter = load_adapter(ROOT / "configs/agents/codebuddy_skillopt.yaml")
    adapter.config["extensions"][1]["context_compaction"]["recent_steps"] = 1
    adapter.config["model"]["max_input_tokens"] = 1000

    def count(self, messages):
        return 1100 if len(messages) == 1 else 140 * len(messages)

    monkeypatch.setattr(Session, "count", count)
    session = Session(adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    for key in ("first", "second"):
        messages.extend([{"role": "assistant", "tool_calls": [{"id": key}]},
                         {"role": "tool", "tool_call_id": key, "content": "output"}])
    with pytest.raises(ContextWindowExceededError, match="summary"):
        session.request({"request": {"model": "trial", "messages": messages, "tools": []}, "outcomes": {}})
    assert session.calls == 0 and not session.skill.log
