#!/usr/bin/env bash
# Run all compatible Harbor tasks found directly under the supplied dataset directory.
set -euo pipefail
SSB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSB_DATASET=""
SSB_CALLER_CWD="$PWD"
SSB_PYTHON="$SSB_ROOT/.venv/bin/python"
SSB_OUTPUT=""
SSB_MODEL=""
SSB_AGENT_CONFIG=""
SSB_MODEL_CONFIG=""
SSB_PROMPT_CONFIG=""
SSB_ENVIRONMENT_CONFIG=""
SSB_STEPS=""
SSB_WALL=""
SSB_TIMEOUT=""
SSB_WORKERS=1
SSB_DRY_RUN=0
usage() {
  cat <<'EOF'
Usage: scripts/run_spreadsheetbench_full.sh --dataset DIR [OPTIONS]
  --model MODEL          Model/provider ID (otherwise YAML model.name, then AGENT_MODEL from environment/.env)
  --agent-config FILE   Agent YAML: harness, extensions, budgets (default: configs/agents/mini_swe_harbor.yaml)
  --model-config FILE   Model/endpoint/request YAML (default: configs/models/local_qwen38-27b.yaml)
  --prompt-config FILE  Prompt templates YAML (default: configs/prompts/mini_swe.yaml)
  --environment-config FILE  Harbor environment YAML (default: configs/environments/harbor_docker.yaml)
  --output DIR           New result directory (default: results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/)
  --workers N            Concurrent independent tasks (default: 1)
  --steps N             Override agent step limit (default profile: 30)
  --wall-time N         Override agent wall time (default profile: 1200)
  --command-timeout N   Override agent.command_timeout_seconds (default profile: 60)
  --dataset DIR         Required: directory containing converted Harbor task folders
  --dry-run             Discover tasks and print settings; no model calls/output run
  -h, --help            Show this help

Example:
  scripts/run_spreadsheetbench_full.sh --dataset datasets/spreadsheetbench-v2 \
    --model openai/deepseek-flash \
    --steps 100 --wall-time 1700 --workers 2 --output results/ssb-full-001

No automatic task retries. Use a new output directory for each experiment.
Model failures (reward 0) count in the denominator; infrastructure errors are separate.
Task errors never stop remaining tasks. After ALL tasks, exit 1 if any infrastructure error occurred.
Invalid global arguments or dataset directories stop before inference.
EOF
}
while (( $# )); do
  case "$1" in
    --model|--output|--workers|--steps|--wall-time|--command-timeout|--dataset|--agent-config|--model-config|--prompt-config|--environment-config)
      (( $# >= 2 )) || { echo "Missing value: $1" >&2; exit 2; }
      case "$1" in
        --model) SSB_MODEL="$2";; --output) SSB_OUTPUT="$2";;
        --workers) SSB_WORKERS="$2";; --steps) SSB_STEPS="$2";;
        --wall-time) SSB_WALL="$2";; --command-timeout) SSB_TIMEOUT="$2";;
        --dataset) SSB_DATASET="$2";;
        --agent-config) SSB_AGENT_CONFIG="$2";; --model-config) SSB_MODEL_CONFIG="$2";;
        --prompt-config) SSB_PROMPT_CONFIG="$2";;
        --environment-config) SSB_ENVIRONMENT_CONFIG="$2";;
      esac
      shift 2;;
    --dry-run) SSB_DRY_RUN=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
  esac
done
[[ -n "$SSB_DATASET" ]] || { echo "--dataset DIR is required" >&2; usage >&2; exit 2; }
for value in "$SSB_WORKERS" "$SSB_STEPS" "$SSB_WALL" "$SSB_TIMEOUT"; do
  [[ -n "$value" ]] || continue
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Budgets/workers must be positive integers" >&2; exit 2; }
done
if [[ -n "$SSB_OUTPUT" && "$SSB_OUTPUT" != /* ]]; then
  SSB_OUTPUT="$SSB_CALLER_CWD/$SSB_OUTPUT"
fi
for variable in SSB_AGENT_CONFIG SSB_MODEL_CONFIG SSB_PROMPT_CONFIG SSB_ENVIRONMENT_CONFIG; do
  if [[ -n "${!variable}" && "${!variable}" != /* ]]; then
    printf -v "$variable" '%s/%s' "$SSB_CALLER_CWD" "${!variable}"
  fi
done
cd "$SSB_ROOT"
[[ -x "$SSB_PYTHON" ]] || { echo "Missing project .venv/bin/python" >&2; exit 2; }
export SSB_ROOT SSB_DATASET SSB_PYTHON SSB_OUTPUT SSB_MODEL SSB_CALLER_CWD
export SSB_STEPS SSB_WALL SSB_TIMEOUT SSB_WORKERS SSB_DRY_RUN
export SSB_AGENT_CONFIG SSB_MODEL_CONFIG SSB_PROMPT_CONFIG SSB_ENVIRONMENT_CONFIG

# Discover the current task set; no frozen protocol or image preflight.
SSB_CONFIG_JSON="$("$SSB_PYTHON" - <<'PY'
import json,os,tomllib
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv
root=Path(os.environ['SSB_ROOT']);load_dotenv(root/'.env')
from agent_research.agents.registry import load_adapter
from agent_research.common.config import DEFAULT_HARBOR_AGENT_CONFIG
from agent_research.common.output import default_output_directory, agent_label
adapter=load_adapter(os.environ['SSB_AGENT_CONFIG'] or DEFAULT_HARBOR_AGENT_CONFIG,
    model_config=os.environ['SSB_MODEL_CONFIG'] or None,
    prompt_config=os.environ['SSB_PROMPT_CONFIG'] or None)
model=adapter.resolve_model_config(os.environ['SSB_MODEL'] or None)['name']
if not model:raise SystemExit('Set --model or AGENT_MODEL in environment/.env')
caller=Path(os.environ['SSB_CALLER_CWD'])
dataset=(caller/Path(os.environ['SSB_DATASET'])).resolve()
if not dataset.is_dir():raise SystemExit(f'Dataset directory not found: {dataset}')
output=((caller/Path(os.environ['SSB_OUTPUT'])).resolve() if os.environ['SSB_OUTPUT'] else
        default_output_directory(dataset.name,agent_label(adapter.config_sources),model,results_root=root/'results'))
dry=os.environ['SSB_DRY_RUN']=='1' 
tasks=sorted(t for t in dataset.iterdir() if t.is_dir() and (t/'task.toml').is_file())
if not tasks:raise SystemExit(f'No Harbor task directories found under: {dataset}')
counts=Counter(tomllib.loads((t/'task.toml').read_text()).get('metadata',{}).get('category','uncategorized') for t in tasks)
if output.exists():raise SystemExit(f'Refusing to overwrite existing output: {output}; specify --output to select a different run directory')
steps=int(os.environ['SSB_STEPS']) if os.environ['SSB_STEPS'] else adapter.config['agent'].get('step_limit',30)
wall=int(os.environ['SSB_WALL']) if os.environ['SSB_WALL'] else adapter.config['agent'].get('wall_time_limit_seconds',1200)
timeout=int(os.environ['SSB_TIMEOUT']) if os.environ['SSB_TIMEOUT'] else (adapter.config['agent'].get('command_timeout_seconds') or 60)
if any(type(value) is not int or value<=0 for value in (steps,wall,timeout)):
    raise SystemExit('Batch budgets must be positive integers')
from agent_research.benchmarks.harbor_environment import describe,load_environment_config,require_single_attempt
environment,environment_source=load_environment_config(os.environ['SSB_ENVIRONMENT_CONFIG'] or None)
require_single_attempt(environment)
config={'output':str(output),'model':model,'config_sources':adapter.config_sources,'dataset':str(dataset),'tasks':len(tasks),'categories':dict(counts),
        'environment_source':environment_source,'environment':describe(environment),
        'steps':steps,'wall_time':wall,
        'command_timeout':timeout,'workers':int(os.environ['SSB_WORKERS']),
        'engineering_smoke':False}
print(json.dumps(config,indent=2))
if not dry:
    output.mkdir(parents=True)
    (output/'batch_config.json').write_text(json.dumps(config,indent=2)+'\n')
    (output/'tasks.nul').write_bytes(b''.join(str(t.resolve()).encode()+b'\0' for t in tasks))
    (output/'model.txt').write_text(model)
    (output/'budgets.txt').write_text(f'{steps} {wall} {timeout}\n')
PY
)"
printf '%s\n' "$SSB_CONFIG_JSON"
(( SSB_DRY_RUN == 0 )) || exit 0
# Resolve custom relative paths after changing to the project root.
SSB_OUTPUT="$("$SSB_PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["output"])' <<< "$SSB_CONFIG_JSON")"
SSB_MODEL="$(cat "$SSB_OUTPUT/model.txt")"
read -r SSB_STEPS SSB_WALL SSB_TIMEOUT < "$SSB_OUTPUT/budgets.txt"
export SSB_OUTPUT SSB_MODEL

run_one() {
  local task="$1" name out rc=0 status_rc=0
  name="${task##*/}"
  out="$SSB_OUTPUT/tasks/$name"
  if ! mkdir -p "$out"; then
    echo "Cannot create output for $name; continuing" >&2
    return 0
  fi
  local -a config_args=()
  [[ -z "$SSB_AGENT_CONFIG" ]] || config_args+=(--agent-config "$SSB_AGENT_CONFIG")
  [[ -z "$SSB_MODEL_CONFIG" ]] || config_args+=(--model-config "$SSB_MODEL_CONFIG")
  [[ -z "$SSB_PROMPT_CONFIG" ]] || config_args+=(--prompt-config "$SSB_PROMPT_CONFIG")
  [[ -z "$SSB_ENVIRONMENT_CONFIG" ]] || config_args+=(--environment-config "$SSB_ENVIRONMENT_CONFIG")
  echo "Starting $name"
  "$SSB_PYTHON" "$SSB_ROOT/scripts/run_harbor_task.py" \
    --task "$task" --output "$out" --model "$SSB_MODEL" \
    --steps "$SSB_STEPS" --wall-time "$SSB_WALL" \
    --command-timeout "$SSB_TIMEOUT" "${config_args[@]}" \
    >"$out/run.log" 2>&1 || rc=$?
  # Bash 3.2 misparses a trailing || when re-importing an exported heredoc.
  # Workers run with set +e, so capture the status immediately after the body.
  "$SSB_PYTHON" - "$out" "$rc" <<'PY'
import json,math,sys
from pathlib import Path
root=Path(sys.argv[1]);files=list(root.glob('jobs/*/*/result.json'))
record={'task':root.name,'status':'error','reward':None,'launcher_exit':int(sys.argv[2])}
try:
    if int(sys.argv[2])!=0:raise ValueError('Launcher failed; inspect run.log')
    if len(files)!=1:raise ValueError('Expected exactly one trial result')
    trial=json.loads(files[0].read_text())
    provenance=json.loads((root/'run_protocol.json').read_text())
    if provenance['run_status']!='completed':raise ValueError('Task run incomplete')
    exception=trial.get('exception_info')
    if exception:
        from agent_research.agents.registry import DEFAULT_HARNESS,harness_manifest
        from agent_research.benchmarks.harbor_dataset import model_failure_score
        record['exception_info']=exception
        # Protocols written before harness selection ran the default harness.
        harness=harness_manifest(provenance.get('composition',{}).get('harness',DEFAULT_HARNESS))
        failure=model_failure_score(trial,harness.display_name)
        rewards=failure.pop('rewards')
        record.update(failure)
    else:
        rewards=trial['verifier_result']['rewards']
    reward=rewards['reward']
    if reward not in (0,1):raise ValueError('Expected binary benchmark reward')
    metrics={}
    for key in ('regression_accuracy','modification_accuracy'):
        if key not in rewards:continue  # Support older binary-only conversions.
        value=rewards[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError(f'Invalid {key}')
        metrics[key]=value
    record.update(status='passed' if reward==1 else 'failed',reward=reward)
    record.update(metrics)
except Exception as error:record['error']=str(error)
from agent_research.common.task_metrics import collect_task_metrics
record['metrics']=collect_task_metrics(root)
temporary=root/'.status.json.tmp'
temporary.write_text(json.dumps(record,indent=2)+'\n')
temporary.replace(root/'status.json')
print(root.name,record['status'])
PY
  status_rc=$?
  if (( status_rc != 0 )); then
    echo "Could not classify $name (exit $status_rc); summary will record an error" >&2
  fi
  # GNU xargs stops dispatching on child exit 255. Never expose a task exit here.
  return 0
}
export -f run_one
# Each worker owns a separate task output directory and container.
SSB_DISPATCH_RC=0
xargs -0 -n 1 -P "$SSB_WORKERS" bash -c 'set +e; run_one "$1"; exit 0' _ < "$SSB_OUTPUT/tasks.nul" || SSB_DISPATCH_RC=$?
export SSB_DISPATCH_RC
"$SSB_PYTHON" - <<'PY'
import json,math,os
from pathlib import Path
from collections import Counter
root=Path(os.environ['SSB_OUTPUT']);records=[]
for name in (root/'tasks.nul').read_bytes().split(b'\0'):
    if not name:continue
    task=Path(name.decode()).name;status=root/'tasks'/task/'status.json'
    try:
        record=json.loads(status.read_text())
        if not isinstance(record,dict) or record.get('task')!=task or record.get('status') not in ('passed','failed','error'):
            raise ValueError('Invalid task status record')
        if record['status'] in ('passed','failed') and record.get('reward') != (1 if record['status']=='passed' else 0):
            raise ValueError('Task status/reward mismatch')
        for key in ('regression_accuracy','modification_accuracy'):
            if key not in record:continue
            value=record[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError(f'Invalid {key}')
    except Exception as error:
        record={'task':task,'status':'error','reward':None,'error':f'Missing/corrupt worker status: {error}'}
    records.append(record)
counts=Counter(r['status'] for r in records)
summary={'total':len(records),'passed':counts['passed'],'failed':counts['failed'],
         'errors':counts['error'],'resolved_fraction_all_tasks':counts['passed']/len(records),
         'dispatcher_exit':int(os.environ.get('SSB_DISPATCH_RC','0')),
         'complete_without_infrastructure_errors':counts['error']==0 and os.environ.get('SSB_DISPATCH_RC','0')=='0','tasks':records}
from agent_research.common.task_metrics import collect_task_metrics, aggregate_metrics
for record in records:
    record.setdefault('metrics',collect_task_metrics(root/'tasks'/record['task']))
summary['metrics']=aggregate_metrics(record['metrics'] for record in records)
summary['accuracy_metrics']={}
for key in ('regression_accuracy','modification_accuracy'):
    values=[r[key] for r in records if r['status'] in ('passed','failed') and key in r]
    summary['accuracy_metrics'][key]={'mean':sum(values)/len(values) if values else None,
                                      'scored_tasks':len(values)}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for kind in ('failed','error'):
    (root/f'{kind}_tasks.txt').write_text(''.join(r['task']+'\n' for r in records if r['status']==kind))
print(json.dumps({k:v for k,v in summary.items() if k!='tasks'},indent=2))
raise SystemExit(0 if summary['complete_without_infrastructure_errors'] else 1)
PY
