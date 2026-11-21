import asyncio
import importlib.util
import json
from types import SimpleNamespace

import pytest
import yaml

from agent_research.common.paths import ROOT
from agent_research.optimizations.rsi_observer import ObserverRequests, ObserverFailure, observer_options
from agent_research.optimizations.self_improvement import write_json
from agent_research.benchmarks.rsi_online import run_online, resume_record


def script():
    spec = importlib.util.spec_from_file_location('recovery_script', ROOT/'scripts/run_rsi_experiment.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


class Transport:
    def __init__(self, responses): self.responses=iter(responses); self.requests=[]
    def request(self, messages, **kwargs):
        self.requests.append(kwargs)
        value=next(self.responses)
        if isinstance(value, Exception): raise value
        text, reason=value
        return SimpleNamespace(usage=None,choices=[SimpleNamespace(
            message=SimpleNamespace(content=text),finish_reason=reason)])
    def serialize(self): return {'request_attempts':len(self.requests)}


def validate(value):
    if not isinstance(value,dict) or set(value)!={'observation'} or not isinstance(value['observation'],str):
        raise ValueError('Invalid observation schema')


def requests(tmp_path, transport, **kwargs):
    options=dict(context_tokens=8000,observation_output_tokens=1200,synthesis_output_tokens=4096,output_retries=2)
    options.update(kwargs.pop('options',{}))
    return ObserverRequests(tmp_path/'observations.json',transport,options=options,
        model='fake',count_tokens=lambda *a:10,write_json=write_json,**kwargs)


def test_retry_json_schema_and_record_all_attempts(tmp_path):
    t=Transport([('{','length'),('[]','stop'),('{"observation":"ok"}','stop')]); r=requests(tmp_path,t)
    assert r.ask('observe',{'id':'a'},{},stage='observation',validate=validate)=={'observation':'ok'}
    calls=json.loads(r.path.read_text())['calls']
    assert [c['status'] for c in calls]==['invalid_output','invalid_output','validated']
    assert calls[0]['finish_reason']=='length' and calls[1]['error_type']=='ValueError'
    assert [c['output_tokens'] for c in calls]==[1200]*3


def test_exhaustion_budget_and_transport_are_distinct(tmp_path):
    r=requests(tmp_path,Transport([('{',None)]*3))
    with pytest.raises(ObserverFailure,match='3 attempts'):
        r.ask('observe',{}, {},stage='observation',validate=validate)
    r=requests(tmp_path,Transport([]),options={'context_tokens':1000})
    with pytest.raises(ObserverFailure,match='context budget'):
        r.ask('observe',{}, {},stage='observation',validate=validate)
    assert r.calls[-1]['status']=='budget_exceeded'
    r=requests(tmp_path,Transport([TimeoutError('unavailable')]))
    with pytest.raises(ObserverFailure,match='transport'):
        r.ask('observe',{}, {},stage='observation',validate=validate)
    assert r.calls[-1]['status']=='transport_failed'


def test_legacy_checkpoint_reuses_only_valid_inputs(tmp_path):
    write_json(tmp_path/'observations.json',{'calls':[
        {'input':{'id':'a'},'response':'{"observation":"cached"}'},
        {'input':{'id':'b'},'response':'{'}],'transport':{'request_attempts':2}})
    t=Transport([('{"observation":"new"}','stop')]); r=requests(tmp_path,t,resume=True)
    assert r.ask('observe',{'id':'a'},{},stage='observation',validate=validate)['observation']=='cached'
    r.ask('observe',{'id':'b'},{},stage='observation',validate=validate)
    assert len(t.requests)==1 and len(r.calls)==3
    assert r.record['previous_transports']==[{'request_attempts':2}]


def test_separate_synthesis_cap(tmp_path):
    t=Transport([('{"observation":"ok"}','stop')]); r=requests(tmp_path,t)
    r.ask('synthesize',{}, {},stage='synthesis',validate=validate)
    assert t.requests[0]['max_tokens']==4096


def protocol():
    return {'mechanism':'online','strategy':'l1','shuffle_seed':42,'online':{'batch_size':1,'shuffle':True}}


def result(names):
    return {'completed':len(names),'errors':0,'reward_metrics':{},'metrics':{},
            'tasks':[{'task':n,'status':'completed','rewards':{'reward':0}} for n in names]}


def test_resume_completed_streams_and_evolution(tmp_path):
    out=tmp_path/'out';out.mkdir(); dispatched=[]; evolutions=[]
    async def dispatch(root,dest,names,state):
        dispatched.append((dest.parent.name,root.name)); return result(names)
    async def evolve(run,root,names,dest,index,previous):
        evolutions.append(index)
        if index==2 and evolutions.count(2)==1: raise KeyboardInterrupt('interrupt during synthesis')
        p=dest/'lessons.json';write_json(p,{});return p
    kwargs=dict(dispatch=dispatch,evolve=evolve,compare=lambda *a:{},smoke=True,environment_config=None)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_online(ROOT/'datasets/mini-dataset',out,protocol(),**kwargs))
    before=list(dispatched)
    asyncio.run(run_online(ROOT/'datasets/mini-dataset',out,protocol(),resume=True,**kwargs))
    saved=json.loads((out/'run_protocol.json').read_text())
    total = len(saved["batch_plan"])
    assert dispatched[:4] == before and len(dispatched) == len(set(dispatched)) == 2 * total
    assert evolutions == [1, 2, 2, *range(3, total)]
    assert saved['status']=='completed' and len(saved['resumptions'])==1
    assert (out/'run_protocol.before_resume_0001.json').exists()
    asyncio.run(run_online(ROOT/'datasets/mini-dataset',out,protocol(),resume=True,**kwargs))
    assert len(dispatched) == 2 * total


def test_resume_rejects_partial_stream_without_mutating_record(tmp_path):
    out=tmp_path/'out';out.mkdir()
    async def dispatch(root,dest,names,state):
        dest.mkdir();raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_online(ROOT/'datasets/mini-dataset',out,protocol(),dispatch=dispatch,evolve=None,
            compare=None,smoke=True,environment_config=None))
    before=(out/'run_protocol.json').read_bytes()
    with pytest.raises(ValueError,match='partial stream'):
        resume_record(out,protocol(),smoke=True)
    assert (out/'run_protocol.json').read_bytes()==before


def test_old_protocol_defaults_and_invalid_limits(tmp_path):
    mod=script(); config=yaml.safe_load((ROOT/'configs/experiments/rsi_v2.yaml').read_text())
    config['observer'].pop('observation_output_tokens');config['observer']['output_tokens']=1200
    p=tmp_path/'config.yaml';p.write_text(yaml.safe_dump(config))
    assert mod.load_protocol(p)['observer']['synthesis_output_tokens']==4096
    config['observer']['output_retries']=-1;p.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='budgets'):mod.load_protocol(p)


@pytest.mark.parametrize('value',[None,'false',0])
def test_observer_thinking_is_an_explicit_boolean(tmp_path,value):
    mod=script(); config=yaml.safe_load((ROOT/'configs/experiments/rsi_v1.yaml').read_text())
    p=tmp_path/'config.yaml'
    assert mod.load_protocol(ROOT/'configs/experiments/rsi_v1.yaml')['observer']['thinking'] is True
    if value is None: config['observer'].pop('thinking')
    else: config['observer']['thinking']=value
    p.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='observer'):mod.load_protocol(p)


@pytest.mark.parametrize("fail_from", [1, 2])
def test_model_failure_retains_previous_complete_state(tmp_path,monkeypatch,fail_from):
    mod=script(); config=yaml.safe_load((ROOT/'configs/experiments/rsi_v2.yaml').read_text())
    config['online']['batch_size']=1
    p=tmp_path/'config.yaml';p.write_text(yaml.safe_dump(config));runs=[]
    async def dispatch(root,dest,*,task_names,rsi_state,**kwargs):
        runs.append((root.name,rsi_state)); return result(task_names)
    def learn(run,root,ids,dest,adapter,*,round_number,**kwargs):
        if round_number>=fail_from:raise ObserverFailure('invalid JSON after retries')
        pack=dest/'lessons.json';write_json(pack,{});return pack
    async def l2(dest,pack,previous,**kw):
        state=dest/'state.json';write_json(state,{'lesson_pack':{}});return state
    monkeypatch.setattr(mod,'load_adapter',lambda *a,**kw:None)
    monkeypatch.setattr(mod,'run_dataset',dispatch);monkeypatch.setattr(mod,'learn',learn)
    monkeypatch.setattr(mod,'evolve_l2',l2)
    args=SimpleNamespace(dataset=ROOT/'datasets/mini-dataset',output=tmp_path/'out',experiment_config=p,
        agent_config=None,model_config=None,prompt_config=None,environment_config=None,workers=1,
        smoke=True,steps=None,train=None,dev=None,test=None,train_ratio=None,resume=False)
    asyncio.run(mod.run(args))
    saved=json.loads((args.output/'run_protocol.json').read_text())
    assert saved['status']=='completed'
    assert saved['batches'][1]['evolution']['status']=='failed_retained_previous'
    states=[state for stream,state in runs if stream=='rsi']
    assert states[0] is None and states[1]==states[2]==states[3]
    assert all(state is None for stream,state in runs if stream=='control')


def test_synthesis_reference_limit_is_host_validated(tmp_path,monkeypatch):
    from agent_research.optimizations import self_improvement as mod
    (tmp_path/'batch_config.json').write_text('{}')
    batch={'model':'fake','composition':{'harness':'mini_swe'},'config_sources':{}}
    evidence=[{'id':str(i),'category':None} for i in range(4)]
    monkeypatch.setattr(mod,'collect_evidence',lambda *a,**kw:(batch,[],evidence,[]))
    bad={'lessons':[{'condition':'editing','action':'check','category':None,'evidence_ids':['0','1','2','3']}]}
    t=Transport([('{"observation":"ok"}','stop')]*4+[(json.dumps(bad),'stop'),('{"lessons":[]}','stop')])
    monkeypatch.setattr(mod,'ChatTransport',lambda **kw:t);monkeypatch.setattr(mod,'count_tokens',lambda *a:1)
    adapter=SimpleNamespace(resolve_model_config=lambda:{'name':'fake','api_key':None,'base_url':None},
        resolve_request_config=lambda:{'request_timeout':1,'retry':{}},config={'model':{}},
        config_sources={},manifest=SimpleNamespace(name='mini_swe'))
    pack=mod.learn(tmp_path,tmp_path,set(),tmp_path,adapter,smoke=False,round_number=1,
        observer={'max_excerpts':4,'max_lessons':6,'max_excerpt_chars':100,'context_tokens':8000,'wall_seconds':10})
    assert json.loads(pack.read_text())['lessons']==[]
    calls=json.loads((tmp_path/'observations.json').read_text())['calls']
    assert calls[-2]['status']=='invalid_output' and '3 evidence' in calls[-2]['error']


def test_observer_source_hash_is_provenance_not_a_lock(tmp_path):
    from agent_research.optimizations.self_improvement import validate_observer_subject
    batch = {"model": "model", "composition": {"harness": "mini_swe"},
             "config_sources": {"agent": {"path": "agent.yaml", "sha256": "before"}}}
    adapter = SimpleNamespace(manifest=SimpleNamespace(name="mini_swe"),
        config_sources={"agent": {"path": "agent.yaml", "sha256": "after"}})
    validate_observer_subject(batch, adapter, {"name": "model"}, tmp_path)
    record = json.loads((tmp_path / "observer_provenance.json").read_text())
    assert record["source_metadata_changed"] is True
    assert record["source_config_sources"] == batch["config_sources"]
    assert record["observer_config_sources"] == adapter.config_sources
    with pytest.raises(ValueError, match="Observer model"):
        validate_observer_subject(batch, adapter, {"name": "different"}, tmp_path)
    adapter.manifest.name = "micro"
    with pytest.raises(ValueError, match="Observer harness"):
        validate_observer_subject(batch, adapter, {"name": "model"}, tmp_path)


@pytest.mark.parametrize("key,value", [("best_of_n", 0), ("best_of_n", True), ("best_of_n", 2.5),
                                      ("temperature", None), ("temperature", float("nan")), ("temperature", -0.1)])
def test_coach_sampling_protocol_bounds(tmp_path, key, value):
    mod = script()
    path = tmp_path / "config.yaml"
    config = yaml.safe_load((ROOT / "configs/experiments/rsi_v2.yaml").read_text())
    config["coach"].pop("best_of_n", None)
    path.write_text(yaml.safe_dump(config))
    assert mod.load_protocol(path)["coach"]["best_of_n"] == 3
    config["coach"][key] = value
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        mod.load_protocol(path)


def test_legacy_partial_coach_keeps_old_dose_and_budget(tmp_path):
    mod = script()
    dest = tmp_path / "evolution"
    (dest / "coach_task").mkdir(parents=True)
    (dest / "coach_run").mkdir()
    write_json(dest / "corpus.json", {})
    write_json(dest / "observations.json", {"calls": []})
    write_json(tmp_path / "run_protocol.json", {"experiment_config": {"coach": {
        "steps": 8, "wall_seconds": 60, "command_timeout": 30, "thinking": True}}})
    profile = {"model": {"name": "test", "base_url": None, "temperature": .8}, "agent": {"step_limit": 6}}
    (dest / "coach_run/mini_swe.override.yaml").write_text(yaml.safe_dump(profile))
    adapter = SimpleNamespace(resolve_model_config=lambda: {"name":"test", "base_url":None})
    first, coach = mod.legacy_coach_attempt(dest, tmp_path, adapter)
    assert coach["steps"] == 6 and coach["temperature"] == .8 and coach["best_of_n"] == 1
    write_json(first / "coach_plan.json", {})
    assert mod.legacy_coach_attempt(dest, tmp_path, adapter) == (first, coach)
