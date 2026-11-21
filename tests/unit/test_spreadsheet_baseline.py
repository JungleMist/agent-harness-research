from copy import deepcopy
import json
import logging
import shlex

import pytest
import yaml
from litellm import ModelResponse
from agent_research.agents.mini_swe.adapter import ROOT, MiniSweAdapter
from agent_research.common.config import extension_options
from agent_research.agents.mini_swe.extensions import ComposedModel, ContextAgent
from agent_research.agents.mini_swe.spreadsheet_tools import SpreadsheetEnvironment, parse_actions
from agent_research.optimizations.context_management import ContextCompactor, ContextCompactionConfig, ContextWindowExceededError, CostLimitExceededError, last_n_observations
from agent_research.prompts.spreadsheetbench import task_context
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError, TimeExceeded
from minisweagent.models.litellm_model import BASH_TOOL
from agent_research.tools.spreadsheet import tool_schemas

TOOLS = tool_schemas(BASH_TOOL)

TASK="Repair the visible workbook.\n\nInput workbook: `/input.xlsx`.\nSave the completed workbook to `/output/result.xlsx`.\n"


def response(name="bash",args=None,n=1):
    return ModelResponse(model="openai/test",choices=[{"index":0,"finish_reason":"tool_calls","message":{
        "role":"assistant","content":"reasoning","tool_calls":[{"id":f"call-{i}","type":"function","function":{
            "name":name,"arguments":json.dumps({"command":"true"} if args is None else args)}} for i in range(n)]}}],
        usage={"prompt_tokens":7,"completion_tokens":3,"total_tokens":10})


def model(**overrides):
    adapter=MiniSweAdapter(ROOT/"configs/agents/spreadsheetbench_swe.yaml",model_config_path=ROOT/"configs/models/spreadsheetbench_qwen38-27b.yaml")
    options=dict(context_options=extension_options(adapter.config,"context_management"),ssb_tools=True,prompts=adapter.config["prompts"],max_input_tokens=32000,max_output_tokens=4000,
                 model_name="openai/test",api_key="test-key-do-not-serialize",cost_tracking="ignore_errors",
                 model_kwargs={"api_base":"http://localhost/v1","timeout":17,"num_retries":0})
    return ComposedModel(**(options|overrides))


def count(items):return sum(len(str(item.get("content",""))) for item in items)


def history(n=8,size=2000):
    result=[{"role":"system","content":"SYSTEM"},{"role":"user","content":"TASK","message_type":"observation"}]
    for i in range(n):
        result.extend([{"role":"assistant","content":f"action-{i}","message_type":"action","tool_calls":[{"id":str(i),"function":{"name":"bash","arguments":"{}"},"type":"function"}]},
                       {"role":"tool","tool_call_id":str(i),"content":f"output-{i}:"+"x"*size,"message_type":"observation"}])
    return result


@pytest.mark.parametrize("name,args,n",[("bash",{},1),("unknown",{},1),("bash",{"command":"true"},2),("bash",{"command":"true"},0),("view_xlsx",{"file_path":"a.xlsx","start_row":True},1),("submit",{"file":"a.xlsx"},1)])
def test_function_contract_rejects_ambiguous_or_invalid_calls(name,args,n):
    with pytest.raises(FormatError):parse_actions(response(name,args,n), tools=TOOLS)


def test_tool_schemas_and_shell_argument_quoting():
    assert [t["function"]["name"] for t in TOOLS]==["bash","submit","view_xlsx"]
    path="/tmp/a; touch SHOULD_NOT_EXIST.xlsx"
    action=parse_actions(response("view_xlsx",{"file_path":path,"mode":"content","sheet":"A B","start_row":1,"end_row":5}), tools=TOOLS)[0]
    assert shlex.split(action["command"])==["view_xlsx",path,"content","A B","1","5"]
    assert action["tool_call_id"]=="call-0"


def test_only_task_visible_fields_are_injected():
    assert task_context(TASK)==dict(instruction="Repair the visible workbook.",spreadsheet_path="/input.xlsx",output_path="/output/result.xlsx")
    with pytest.raises(ValueError,match="requires Harbor task text"):task_context("no paths")


def test_last_n_source_semantics_and_raw_history_preserved():
    raw=history();original=deepcopy(raw);filtered=last_n_observations(raw,3)
    assert filtered[1]["content"]=="TASK"
    assert all(filtered[3+2*i]["content"].startswith("Old environment output:") for i in range(5))
    assert all(filtered[3+2*i]["content"]==raw[3+2*i]["content"] for i in range(5,8))
    assert raw==original
    raw[3]["tags"]=["keep_output"]
    assert last_n_observations(raw,3)[3]["content"]==raw[3]["content"]


def test_compaction_is_incremental_and_does_not_mutate_raw_history():
    calls=[]
    def summarize(prompt,limit):calls.append((prompt,limit));return "MEMORY-"+str(len(calls))
    compactor=ContextCompactor(ContextCompactionConfig(enabled=True),10000,count,summarize,logging.getLogger("test"))
    raw=history();original=deepcopy(raw);first=compactor.prepare(raw)
    assert compactor.covered_steps==5 and len(calls)==1 and len(first)==9
    assert first[:2]==raw[:2] and "action-4" in calls[0][0] and "action-5" not in calls[0][0]
    assert compactor.prepare(raw)==first and len(calls)==1
    compactor.prepare(history(9))
    assert compactor.covered_steps==6 and len(calls)==2
    assert "MEMORY-1" in calls[-1][0] and "action-5" in calls[-1][0] and "action-0" not in calls[-1][0]
    assert raw==original


def test_emergency_keeps_matched_pairs_or_exits_if_fixed_context_cannot_fit():
    c=ContextCompactor(ContextCompactionConfig(enabled=True),10000,count,lambda *_:"memory",logging.getLogger("test"))
    raw=history();original=deepcopy(raw);result=c.emergency(raw,500)
    assert count(result)<=500 and result[:2]==raw[:2] and raw==original
    assert {x["tool_calls"][0]["id"] for x in result if x.get("message_type")=="action"}=={x["tool_call_id"] for x in result if x.get("role")=="tool"}
    raw[0]["content"]="FIXED"*5000
    with pytest.raises(ContextWindowExceededError):c.emergency(raw,500)


def test_summary_failure_is_marked_but_budget_abort_is_not_swallowed():
    def unavailable(*_):raise RuntimeError("summary unavailable")
    c=ContextCompactor(ContextCompactionConfig(enabled=True),10000,count,unavailable,logging.getLogger("test"))
    c.prepare(history());assert "omitted after a summary failure" in c.summary and c.covered_steps==5
    def abort(*_):raise CostLimitExceededError("budget")
    c.reset();c.summarize=abort
    with pytest.raises(CostLimitExceededError):c.prepare(history())
    assert c.covered_steps==0
    assert c.events == [{"reason": "trigger", "before_tokens": count(history())}]


def test_summary_transport_has_no_tools_and_does_not_serialize_key(monkeypatch):
    import litellm
    requests=[]
    def completion(**kwargs):
        requests.append(kwargs)
        if "tools" in kwargs:return response()
        return ModelResponse(model="openai/test",choices=[{"message":{"role":"assistant","content":"remember input.xlsx A1"},"finish_reason":"stop","index":0}],usage={"prompt_tokens":11,"completion_tokens":4,"total_tokens":15})
    monkeypatch.setattr(litellm,"completion",completion)
    monkeypatch.setattr(litellm,"token_counter",lambda **_:10)
    monkeypatch.setattr(litellm.cost_calculator,"completion_cost",lambda *_,**__:0.1)
    m=model()
    m.query([{"role":"user","content":"task","message_type":"observation","extra":{"metadata":"not sent"}}])
    assert m.summarize_context("summarize",1200)=="remember input.xlsx A1"
    assert [t["function"]["name"] for t in requests[0]["tools"]]==["bash","submit","view_xlsx"]
    assert requests[0]["tools"][0] == BASH_TOOL
    assert requests[0]["max_tokens"]==4000
    assert "extra" not in requests[0]["messages"][0] and "message_type" not in requests[0]["messages"][0]
    assert "tools" not in requests[1] and "tool_choice" not in requests[1] and requests[1]["max_tokens"]==1200
    assert all(r["api_key"]=="test-key-do-not-serialize" and r["api_base"]=="http://localhost/v1" and r["timeout"]==17 for r in requests)
    assert m.summary_usage[0]["prompt_tokens"]==11
    assert "test-key-do-not-serialize" not in json.dumps(m.serialize())


def test_context_rejection_retries_once_with_emergency_compaction(monkeypatch):
    import litellm
    calls=[]
    def completion(**kwargs):
        calls.append(deepcopy(kwargs["messages"]))
        if len(calls)==1:raise litellm.ContextWindowExceededError(message="rejected",model="test",llm_provider="openai")
        return response()
    monkeypatch.setattr(litellm,"completion",completion)
    monkeypatch.setattr(litellm.cost_calculator,"completion_cost",lambda *_,**__:0.1)
    m=model(max_input_tokens=10000);m.count_tokens=count;m.context.count_tokens=count
    m.query(history())
    assert len(calls)==2 and count(calls[1])<=5000 and m.context_requests[-1]["context_retry"]


class FakeEnvironment(LocalEnvironment):
    def execute(self,action,cwd="",*,timeout=None):
        command=action["command"]
        if command.endswith("; submit"):self._check_finished({"output":"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n","returncode":0})
        if "import base64,json,pathlib;" in command:return {"output":"","returncode":0,"exception_info":""}
        return {"output":"VISIBLE-RAW-OUTPUT\n"+"x"*2000,"returncode":0,"exception_info":""}


def test_upstream_run_loop_preserves_trace_and_counts_summary_calls(tmp_path,monkeypatch):
    monkeypatch.setattr(ComposedModel,"count_tokens",lambda self,h:count(h))
    path=tmp_path/"model.yaml"
    path.write_text(yaml.safe_dump({"model":{"name":"openai/test","base_url":"http://localhost/v1","max_input_tokens":10000,"max_output_tokens":4000}}))
    adapter=MiniSweAdapter(ROOT/"configs/agents/spreadsheetbench_swe.yaml",model_config_path=path)
    result,data=adapter.run(TASK,workdir=tmp_path,output=tmp_path/"trajectory.json",smoke=True,environment=FakeEnvironment())
    assert result["exit_status"]=="Submitted"
    baseline=data["info"]["context_management"]
    assert baseline["summary_usage"] and baseline["context_compaction"]
    actions=[m for m in data["messages"] if m.get("role")=="assistant"]
    assert data["info"]["model_stats"]["api_calls"]==len(actions)+len(baseline["summary_usage"])
    assert {m["tool_calls"][0]["function"]["name"] for m in actions}=={"bash","view_xlsx","submit"}
    assert "Input File:** /input.xlsx" in data["messages"][1]["content"]
    tools=[m for m in data["messages"] if m.get("role")=="tool"]
    assert len(tools)==5 and all("VISIBLE-RAW-OUTPUT" in m["extra"]["raw_output"] for m in tools)
    assert not any("Old environment output:" in m["content"] for m in tools)
    assert data["info"]["engineering_smoke"]


def test_summary_calls_use_the_shared_agent_budget():
    m=model();agent=ContextAgent(m,FakeEnvironment(),system_template="s",instance_template="{{ task }}",step_limit=2)
    agent.reserve_summary_call();agent.reserve_summary_call()
    assert agent.n_calls==2
    with pytest.raises(CostLimitExceededError):agent.reserve_summary_call()


def test_consecutive_timeouts_exit_and_success_resets_the_counter():
    class TimeoutEnv(LocalEnvironment):
        def execute(self,action,cwd="",*,timeout=None):
            if action["command"].endswith("; ok"):return {"output":"ok","returncode":0}
            return {"output":"partial","returncode":-1,"extra":{"exception_type":"TimeoutExpired"}}
    env=SpreadsheetEnvironment(TimeoutEnv(),timeout_template="{{ command }} cancelled after {{ timeout }}")
    env.installed=True
    assert "cancelled" in env.execute({"command":"slow"})["output"]
    env.execute({"command":"ok"});assert env.consecutive_timeouts==0
    env.execute({"command":"slow"});env.execute({"command":"slow"})
    with pytest.raises(TimeExceeded):env.execute({"command":"slow"})


def test_scripted_smoke_uses_listed_sheet_before_optional_row_bounds():
    from agent_research.agents.mini_swe.extensions import ScriptedComposedModel
    selected=model()
    scripted=ScriptedComposedModel(task_context=task_context(TASK),context_options=selected.context_options.model_dump(),ssb_tools=True,
        prompts=selected.prompts,max_input_tokens=32000,max_output_tokens=4000,
        model_name="openai/harness-smoke",cost_tracking="ignore_errors")
    scripted._request([])
    result=scripted._request([{"role":"tool","content":"<observation>Loading workbook: /input.xlsx\nSheets: ['A B']</observation>"}])
    args=json.loads(result.choices[0].message.tool_calls[0].function.arguments)
    assert args["sheet"]=="A B" and args["start_row"]==1 and args["end_row"]==5


def test_compaction_keeps_complete_multi_tool_turns():
    calls = [{"id": call_id, "function": {"name": "bash", "arguments": "{}"}}
             for call_id in ("a", "b")]
    raw = history(5)
    raw[2]["tool_calls"] = calls
    raw[3]["tool_call_id"] = "a"
    raw.insert(4, {"role": "tool", "tool_call_id": "b", "content": "second tool result",
                   "message_type": "observation"})
    original = deepcopy(raw)
    summaries = []

    def summarize(prompt, limit):
        summaries.append(prompt)
        return "memory"

    compactor = ContextCompactor(
        ContextCompactionConfig(enabled=True), 10000, count, summarize, logging.getLogger("test"))
    for output in (compactor.prepare(raw), compactor.emergency(raw, 500)):
        call_ids = {call["id"] for item in output for call in item.get("tool_calls", [])}
        assert call_ids == {item["tool_call_id"] for item in output if item["role"] == "tool"}
        assert {"a", "b"}.isdisjoint(call_ids)
    assert len(summaries) == 1 and "second tool result" in summaries[0]
    assert raw == original


def test_ssb_tools_can_run_without_context_management(tmp_path):
    profile = yaml.safe_load((ROOT / "configs/agents/spreadsheetbench_swe.yaml").read_text())
    profile.pop("prompt_config")
    profile["extensions"] = [{"name": "ssb-tools"}]
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump(profile))
    adapter = MiniSweAdapter(path, prompt_config_path=ROOT / "configs/prompts/spreadsheetbench_swe.yaml")
    result, data = adapter.run(TASK, workdir=tmp_path, output=tmp_path / "trace.json",
                               smoke=True, environment=FakeEnvironment())
    assert result["exit_status"] == "Submitted"
    assert "ssb-tools" in data["info"] and "context_management" not in data["info"]
    assert {call["function"]["name"] for msg in data["messages"]
            for call in msg.get("tool_calls", [])} == {"bash", "submit", "view_xlsx"}
