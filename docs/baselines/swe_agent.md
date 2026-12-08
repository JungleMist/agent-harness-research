# Official SpreadsheetBench-2 SWE-agent Harness Baseline

This harness integrates the **official upstream SpreadsheetBench-2 `SWE-agent` implementation** as a first-class registered harness (`harness.name: swe_agent`) alongside `mini_swe` and `micro`. It allows factorial within-cell and cross-harness comparisons (`model × base_harness × extensions`) under the project's shared Harbor evaluation, budget, timeout, and trajectory protocols.

## Source & Provenance

- **Upstream repository:** `https://github.com/RUCKBReasoning/SpreadsheetBench-2` (`main` branch, `SWE-agent/` subdirectory)
- **Pinned commit SHA:** `3f71185636520f659f1edf303bd1b4d5451bb46b`
- **Vendored path:** `third_party/swe-agent/` (unmodified verbatim copy, editable install `sweagent==1.1.0` with `swe-rex==1.4.0`, MIT license)
- **Provenance manifest:** `third_party/swe-agent.provenance.json` (records repository URL, commit SHA, license, and SHA256 hashes for all 190 vendored files)
- **Pure upstream boundary:** `third_party/swe-agent/` contains the official upstream `SWE-agent` checkout only (`config/spreadsheet.yaml`, `tools/view_xlsx/`, `tools/submit/`) and excludes JungleMist personal-fork additions (`context_compaction.py`, `config/spreadsheet_compact.yaml`). Context compaction and observation truncation come from the project's independent `context_management` extension (`optimizations/context_management.py`), ensuring identical optimization semantics across `mini_swe`, `micro`, and `swe_agent`.

## Architecture & Persistent Bash Session Semantics

The integration lives under `src/agent_research/agents/swe_agent/` and never imports `minisweagent` or `agents.{mini_swe,micro}`:

- **`__init__.py` & `manifest.py`:** Configures `LITELLM_LOCAL_MODEL_COST_MAP`, `SWE_AGENT_TRAJECTORY_DIR`, `SWE_AGENT_LOG_DIR`, and `SWE_AGENT_CACHE_DIR` under `.cache/swe-agent/` before any `sweagent`/`swerex`/`litellm` import. `MANIFEST` exposes capabilities `CAPABILITIES - {"loop.control"}`, `atif_agent_name="swe-agent"`, `harbor_agent_name="research-swe-agent"`, and `native_trajectory="swe-agent.trajectory.json"`.
- **`runtime.py` (`ExecutorDeployment`, `PersistentBashRuntime`):** Implements SWE-ReX `AbstractDeployment` and `AbstractRuntime` over a neutral `Executor` (`LocalExecutor` or `HarborExecutor`):
  - **Local host (`LocalExecutor`):** Maintains an in-process PTY-backed `/bin/bash --norc --noprofile` session (`_LocalBashSession`) using randomized sentinel markers to capture stdout/stderr and exit codes across steps.
  - **Harbor container (`HarborExecutor`):** Launches a detached stdlib Python daemon in `/tmp/swe-session-<uuid>/` owning a PTY-backed `/bin/bash --norc --noprofile` session in `/workspace` and serving RPC over a Unix domain socket (with an atomic file-IPC fallback when `AF_UNIX` connect is restricted). Only `python3` and `/bin/bash` are required inside the task container.
  - **Persistent state:** Working directory (`cd`), exported environment variables (`export`), shell variables, `$PATH` updates from `ToolHandler.install()`, and `/root/state.json` persist across steps. Because `SWEEnv.reset()` executes `cd /` when `repo=None`, `SweAgentAdapter` passes `post_startup_commands=['cd "${_SWE_WORKDIR:-.}"']` and resets execution metrics right after setup so setup commands are excluded from `tool_calls`.
  - **Non-root `/root` virtual redirection:** On startup, `PersistentBashRuntime` probes whether `/root` is writable. On macOS or non-root containers, `/root` paths (`/root/tools/...`, `/root/state.json`, `/root/.swe-agent-env`) and `$ROOT` are transparently redirected to `<session_dir>/root`, allowing unmodified `ToolHandler.install()` to run without root privileges.
  - **Timeouts & submission:** All session commands route through `agent_research.common.execution.ExecutionEnvironment` (`command_timeout_seconds`). Single timeouts interrupt the foreground process group without killing the persistent shell and return timeout feedback; completed commands (including nonzero exits) reset the counter; 3 consecutive command timeouts raise `StopDecision(ExitStatus.TIME_EXCEEDED)` while preserving the 3rd timeout observation. When `ssb-tools` is omitted (`bundles=[]`), `plain_submission_marker=True` translates a zero-exit `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` first line into `<<SWE_AGENT_SUBMISSION>>` (nonzero exit codes never submit).
- **`model.py` (`ResearchSweModel`, `SmokeSweModel`):** Subclasses `sweagent.agent.models.AbstractModel`, delegating transport, retries, `DeadlineExceeded`, sampling/thinking/cost-tracking, `count_tokens`, and `max_output_tokens` (`setdefault("max_tokens", ...)`) to `common/llm.py:ChatTransport`. Credentials are never stored in `GenericAPIModelConfig` or serialized.
- **`agent.py` (`ResearchSweDefaultAgent`):** Subclasses `sweagent.agent.agents.DefaultAgent` and implements `Ledger`. Keeps raw `self.history` and `self.chat_messages` intact while applying `ContextPipeline` (`last_n_observations`, `observation_truncation`, `context_compaction`, 1-shot `emergency()` on `ContextWindowExceededError`) and/or `gepa_context` (`before_prepare`, `outbound`, `audit`) only on outbound requests. Summary calls share `step_limit`, `cost_limit`, and `wall_time_limit_seconds` via `Ledger` before reserving the main action call.
- **`adapter.py` & `benchmarks/harbor_agent.py`:** `SweAgentAdapter` wires `ToolConfig` (`FunctionCallingParser`, `enable_bash_tool=True`, and `third_party/swe-agent/tools/{submit,view_xlsx}` when `ssb-tools` is enabled) and `SWEEnv(repo=None)`. `ResearchSweAgent` runs inside the shared Harbor agent wrapper.

## Dual Trajectories & Metrics

`src/agent_research/agents/swe_agent/trajectory.py` writes two trajectory files per run:

1. **Authentic SWE-agent `.traj`** (`raw_traj_path(output)`, e.g. `swe-agent.traj` beside `swe-agent.trajectory.json`): Preserves upstream `DefaultAgent.get_trajectory_data()` (`trajectory`, `history`, `info`), scrubbed of any `api_key` values. Naming it `.traj` prevents `common/task_metrics.py` and `common/trajectory.py` from mistaking it for an OpenAI-chat trace.
2. **OpenAI-chat `.trajectory.json`** (`swe-agent.trajectory.json`, format `swe-agent-chat-1`): Matches the project's shared chat schema (`info.model_stats`, `info.execution`, `info.context_management`, `info.gepa_context`, `info.ssb-tools`, `info.swe_agent_version`, `info.raw_traj_path`, `messages` with `tool_calls`, `extra.response`, `extra.returncode`, `extra.raw_output`, `role: "exit"`).

`ResearchSweAgent` converts the chat trajectory into observation-enriched ATIF `trajectory.json` (`agent.name == "swe-agent"`) and `agent/metrics.json`. Note that in `info.execution.tool_calls_by_name`, `SWEEnv.communicate` executes all session actions as `BashAction`s so `execution.tool_calls_by_name` counts `"bash"`, while assistant `tool_calls` in `swe-agent.trajectory.json` and ATIF retain the exact called tool names (`"bash"`, `"view_xlsx"`, `"submit"`).

## Profiles & CLI Commands

Four canonical agent profiles live in `configs/agents/`:

- `swe_agent_harbor.yaml`: Minimal Harbor smoke profile (plain bash, no extensions, 30 steps / 1200s wall / 60s command timeout).
- `swe_agent.yaml`: Native Bash + `context_management` (`last_n_observations: 3`, compaction `trigger_ratio: 0.9`, 100 steps / 3600s wall / 120s command timeout), mirroring `mini_swe.yaml`.
- `swe_agent_ssb.yaml`: Official SpreadsheetBench-2 style profile (`prompt_config: ../prompts/spreadsheetbench_swe.yaml`, `ssb-tools` without compaction, 50 steps / 3600s wall / 60s command timeout).
- `swe_agent_ssb_compact.yaml`: Compaction-enabled SpreadsheetBench-2 profile (`prompt_config: ../prompts/spreadsheetbench_swe.yaml`, `context_management` `trigger_ratio: 0.8` + `ssb-tools`, 50 steps / 3600s wall / 120s command timeout), mirroring `spreadsheetbench_swe.yaml`.

```bash
# Offline host smoke
uv run --locked python scripts/run_agent.py --smoke \
  --agent-config configs/agents/swe_agent_harbor.yaml

# Single Harbor task (SpreadsheetBench-2 SWE-agent + compaction)
uv run --locked python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 \
  --agent-config configs/agents/swe_agent_ssb_compact.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml

# Batch dry-run over mini-dataset
uv run --locked python scripts/run_benchmark.py \
  --dataset datasets/mini-dataset --dry-run \
  --agent-config configs/agents/swe_agent_ssb_compact.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml
```

## Comparison with `spreadsheetbench_swe.yaml` (`mini_swe`)

| Dimension | `spreadsheetbench_swe.yaml` (`mini_swe`) | `swe_agent_ssb_compact.yaml` (`swe_agent`) |
|---|---|---|
| Base loop | `minisweagent.agents.default.DefaultAgent` | Upstream `sweagent.agent.agents.DefaultAgent` |
| Shell execution | Stateless per-command subprocesses (`LocalExecutor` / `HarborExecutor`) | Persistent PTY Bash session (`ExecutorDeployment` / `PersistentBashRuntime`) preserving `cd`, env exports, shell vars, `/root/state.json` |
| `ssb-tools` delivery | `tools/spreadsheet.py` copies `view_xlsx.py` to task-local dir, maps `submit` to completion marker | Official `third_party/swe-agent/tools/{submit,view_xlsx}` bundles installed via `ToolHandler.install()` (with `/root` redirection when non-root) |
| Prompts | `configs/prompts/spreadsheetbench_swe.yaml` | Same `configs/prompts/spreadsheetbench_swe.yaml` |
| Context & GEPA | `ContextPipeline` (`last_n_observations`, `observation_truncation`, `ContextCompactor` 0.8, 1-shot emergency), `gepa_context`, `apply_state` | Identical shared `ContextPipeline`, `gepa_context`, and `apply_state` on outbound queries; raw `history` and `chat_messages` preserved |
| Shared budget & timeouts | `Ledger` (`step_limit=50`, `wall_time=3600`, summary calls share budget), `ExecutionEnvironment` 3-timeout `TimeExceeded` | Identical `Ledger` shared budget and `ExecutionEnvironment` 3-timeout `TimeExceeded` |
| Trajectories | `mini-swe-agent.trajectory.json` + enriched ATIF (`agent.name="mini-swe-agent"`) + `metrics.json` | Dual `swe-agent.traj` + `swe-agent.trajectory.json` + enriched ATIF (`agent.name="swe-agent"`) + `metrics.json` |
