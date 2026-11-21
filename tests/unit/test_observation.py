from copy import deepcopy
from pathlib import Path
import logging
import pytest
from agent_research.optimizations.observation import ObservationTruncator, ObservationTruncationConfig, archive_output
from agent_research.optimizations.context_management import ContextPipeline, ContextCompactionConfig
from agent_research.common.executors import LocalExecutor
from agent_research.common.execution import ExecutionEnvironment


def count(history):
    return sum(len(m['content']) for m in history)


def observation(text, path='/tmp/full.txt', code=0):
    return {'role':'tool','tool_call_id':'call-1','content':text,'extra':{
        'raw_output':text,'returncode':code,'observation_artifact':path,'observation_sha256':'abc'}}


def truncator(**kw):
    return ObservationTruncator(ObservationTruncationConfig(enabled=True,max_tokens=1024,**kw),count)


def test_rows_and_raw_trajectory():
    raw='Sheet: Data\nColumns: A to H\n'+''.join(f'Row {i}: '+str([i]*8)+'\n' for i in range(400))
    original=[observation(raw)]; copy=deepcopy(original); processor=truncator()
    result=processor.apply(copy)
    assert original[0]['content']==raw
    assert result[0]['extra']['raw_output']==raw
    assert len(result[0]['content'])<=1024
    assert 'Row 0:' in result[0]['content'] and 'Row 399:' in result[0]['content']
    assert 'omitted' in result[0]['content'] and '/tmp/full.txt' in result[0]['content']
    processor.apply(deepcopy(original))
    assert [e['first_display'] for e in processor.events]==[True,False]


def test_preview_is_computed_once_and_keeps_head_tail_priority():
    calls=[]
    def counting(history):
        calls.append(1); return count(history)
    raw=''.join(f'line {i:05d}\n' for i in range(5000))
    processor=ObservationTruncator(ObservationTruncationConfig(enabled=True,max_tokens=1024),counting)
    first=processor.apply([observation(raw)])[0]['content']
    retained=processor.events[0]['retained_output_lines']
    assert len(first)<=1024 and len(calls)<60  # O(log n) renders, not one per line
    assert retained[0]==1 and retained[-1]==5000
    # The selection is the longest fitting head/tail prefix: one more candidate overflows.
    assert len(first)+len('L0000: line 00000\n')>1024
    calls.clear()
    assert processor.apply([observation(raw)])[0]['content']==first and not calls
    assert [e['first_display'] for e in processor.events]==[True,False]


def test_wide_formula_is_explicitly_incomplete():
    result=truncator().apply([observation('=SUM('+('A1,'*2000)+')')])[0]['content']
    assert 'INCOMPLETE text/formula' in result and len(result)<=1024
    assert 'slice characters' in result


def test_middle_error_and_failure_tail():
    raw='data\n'*1000+'Traceback (most recent call last):\n  user.py, line 8\nValueError: wrong shape\n'+'data\n'*1000
    result=truncator().apply([observation(raw,code=1)])[0]['content']
    assert 'ValueError: wrong shape' in result


def test_archive_failure_retains_output():
    class Broken:
        def execute(self,*a,**kw): return {'returncode':1,'output':'disk full'}
    result=archive_output(Broken(),{'output':'X'*3000,'returncode':0})
    assert 'observation_artifact' not in result['extra']
    message=observation('X'*3000,path=None)
    assert truncator().apply([message])[0]['content']=='X'*3000


def test_disabled_and_non_tool_are_untouched():
    history=[observation('X'*3000),{'role':'user','content':'task'*1000}]
    before=deepcopy(history)
    disabled=ObservationTruncator(ObservationTruncationConfig(),count)
    assert disabled.apply(history)==before
    assert truncator().apply(history)[1]==before[1]


def test_last_n_not_resurrected():
    pipeline=ContextPipeline(last_n=1,compaction=ContextCompactionConfig(enabled=False),
       max_input_tokens=10000,count_tokens=count,summarize=lambda *a:'summary',logger=logging.getLogger(),
       observation_truncation=ObservationTruncationConfig(enabled=True,max_tokens=1024))
    history=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    history += [dict(observation('row\n'*1000),tool_call_id=f'call-{i}') for i in range(3)]
    result=pipeline.prepare(history)
    assert result[2]['content'].startswith('Old environment output:')
    assert result[3]['content'].startswith('Old environment output:')
    assert len(result[4]['content'])<=1024
    assert history[2]['content']=='row\n'*1000


def test_real_archive_unicode_chunking_and_no_rerun(tmp_path):
    executor=LocalExecutor(cwd=tmp_path)
    raw='中文😀\n'*15000
    result=archive_output(executor,{'output':raw,'returncode':2})
    path=Path(result['extra']['observation_artifact'])
    try:
        assert path.read_text()==raw
        assert result['returncode']==2
        # Read a precise character range, including a very wide Unicode line.
        assert path.read_text()[345:377]==raw[345:377]
    finally: path.unlink(missing_ok=True)
    env=ExecutionEnvironment(executor,archive_observations=True)
    out=env.execute({'command':'echo touched >> marker; printf captured'})
    path=Path(out['extra']['observation_artifact'])
    try:
        assert (tmp_path/'marker').read_text()=='touched\n'
        assert path.read_text()=='captured'
        assert env.serialize()['info']['execution']['tool_calls']==1
    finally: path.unlink(missing_ok=True)


@pytest.mark.parametrize('harness',['mini_swe','micro'])
def test_harness_enabled_roundtrip(harness,tmp_path,monkeypatch):
    import yaml
    from agent_research.agents.registry import load_adapter
    from agent_research.common.paths import ROOT
    # Both harnesses use the same deterministic smoke script and local executor.
    config=yaml.safe_load((ROOT/'configs/agents/mini_swe.yaml').read_text())
    config['harness']['name']=harness
    config['extensions'][0]['observation_truncation']={'enabled':True,'max_tokens':512}
    config['extensions'][0]['context_compaction']['enabled']=False
    config['model']={'name':'openai/test','max_input_tokens':32000,'max_output_tokens':1000}
    path=tmp_path/'agent.yaml'; path.write_text(yaml.safe_dump(config))
    import agent_research.agents.mini_swe.extensions as mini
    import agent_research.agents.micro.smoke as micro
    commands=("python3 -c \"print('0123456789 ' * 2000)\"", "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'")
    monkeypatch.setattr(mini,'SMOKE_COMMANDS',commands)
    monkeypatch.setattr(micro,'SMOKE_COMMANDS',commands)
    adapter=load_adapter(path)
    result,data=adapter.run('test output',workdir=tmp_path,output=tmp_path/'trace.json',smoke=True)
    assert result['exit_status']=='Submitted'
    events=data['info']['context_management']['observation_truncation']
    assert events and events[0]['display_tokens']<=512
    # Per-component attribution travels with every context_management trajectory.
    components=data['info']['context_management']['source']['components']
    assert any(item['origin']=='fork_addition' for item in components)
    observations=[m for m in data['messages'] if m['role']=='tool']
    assert len(observations[0]['extra']['raw_output'])>10000
    for message in observations:
        artifact=message.get('extra',{}).get('observation_artifact')
        if artifact: Path(artifact).unlink(missing_ok=True)
