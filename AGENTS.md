# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this repo is

Research scaffold for studying agent-harness optimizations around a pinned baseline: **Harbor 0.25.0 + mini-SWE-agent 2.4.6** (Harbor upgraded from 0.22.0 on 2026-11-04), Python 3.13.x, uv-managed. The current phase runs SpreadsheetBench-2 benchmark trials and RSI self-improvement experiments through Harbor Docker containers. This is research code, not a product.

**Read before editing:** `README.md` (Chinese; chronological source of truth — the newest dated sections win), `CLAUDE.md`, and `BENCHMARK_PROTOCOL.md` before touching benchmark or protocol code. For environment-dependent work (Python/uv, Docker/Harbor images, datasets, model endpoints, or setting up a new machine), consult [the server environment guide](docs/server_environment_guide.md) first; it records the current server snapshot and the known server-vs-personal-computer differences.

## Research principle: factorial treatment effects

The research question is how the treatment effect of an agent-harness optimization varies across models and base harnesses. A cell is a model × base harness combination. Treat every current and future optimization as a separately selectable intervention, including domain toolsets, documentation injection, RSI lesson reuse, and GEPA prompt optimization.

- `context_management` is a **required component of the base harness** for every real-inference cell, not an optional on/off optimization intervention (sub-policy comparisons such as `observation_truncation` or input budget levels must still keep working `context_management` enabled on both control and treatment arms).
- **Any API context-limit / context-window overflow error** (provider context-length rejection or `ContextWindowExceededError`) is **outside the research scope and must never occur**; treat any occurrence as a harness or model-budget misconfiguration to fix and rerun, never as a valid model score or failure-mode signal.

- Design the within-cell control first. Compare treatment and control on the same task IDs under the same evaluation protocol, holding other factors fixed. Estimate the paired difference Δ = metric(treatment) − metric(control). When estimating the incremental effect of B in the presence of A, compare A+B with A.
- Compare the resulting Δ values across cells. Keep absolute scores as baseline context and report uncertainty, scoring coverage, failures, and actual resource use alongside effects.
- For methods with a dose such as iteration count, intensity, or budget, specify dose levels and the control before running, then record the dose–response. Scope learned state and artifacts to their experiment and start each cell from its declared initial state.

Apply this principle when adding an optimization, choosing its configuration boundary, or interpreting benchmark results. See [the RSI proposal](docs/architecture/rsi_self_improvement.md) for one application.

## Commands

Run everything from the repo root with uv:

```bash
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/.cache/uv"
git submodule update --init --recursive    # never --remote; pinned to v2.4.6
uv sync --locked
uv lock --check && uv pip check

uv run --locked pytest -q                     # Docker tests skipped by default
RUN_DOCKER_TESTS=1 uv run --locked pytest -q  # incl. real Harbor → Docker → verifier trials
uv run --locked pytest tests/integration/test_mini_swe.py   # single file

uv run --locked python scripts/run_agent.py --smoke      # offline single-task smoke (host)
uv run --locked python scripts/run_benchmark.py --smoke  # one Harbor Docker smoke trial
```

No linter or formatter is configured. If `uv.lock` is missing from the repo root, the `uv run --locked` commands above fail — see the Pinning section for what to do instead of regenerating it.

SpreadsheetBench runs (details in `BENCHMARK_PROTOCOL.md`):

```bash
.venv/bin/python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 \
  --output results/my-run --model PROVIDER/MODEL --steps 100 --wall-time 1700
scripts/run_spreadsheetbench_full.sh --dataset datasets/spreadsheetbench-v2 --workers 8 --output results/full-run
```

## Layout

- `src/agent_research/` — implemented modules:
  - `agents/mini_swe/adapter.py` (thin adapter over the upstream `DefaultAgent` loop; smoke model, credential-safe transport with request timeout/retry), `agents/mini_swe/extensions.py` + `spreadsheet_tools.py` (bindings for independent context and tool extensions), `agents/swe_agent/` (`SweAgentAdapter`, `ExecutorDeployment`/`PersistentBashRuntime`, `ResearchSweModel`/`SmokeSweModel`, `ResearchSweDefaultAgent`, dual `.traj` + `.trajectory.json` serialization over official SpreadsheetBench-2 `sweagent==1.1.0`), `benchmarks/harbor_agent.py` (shared Harbor agent for all harnesses: `ResearchMiniSweAgent`, `ResearchMicroAgent`, `ResearchSweAgent`) + `benchmarks/harbor_executor.py`, `agents/micro/` (micro harness), `agents/registry.py`, `tools/`, `common/config.py` (config composition), `benchmarks/harbor_dataset.py` (generic local Harbor dataset dispatch), `common/output.py` (default run directories), `common/trajectory.py` (per-task exports), `optimizations/context_management.py` (compactor ported from JungleMist's fork, not upstream; upstream SWE-agent LastNObservations; see component provenance), `prompts/` (prompt config validation/composition; `spreadsheetbench.py` injects task-visible paths), `resources/spreadsheetbench_swe/` (licensed `view_xlsx.py`, source provenance, MIT license).
  - RSI: the strategy axis is the standalone `src/rsi/` package (no `agent_research` imports): `TrajectoryRecord` (ATIF file + task metadata) input, `L1`/`L2` methods validated at construction with an injected `ClientFactory` (and `CoachRunner` for L2), structured `AgentState` output; `schema.py` stays stdlib-only because the coach sandbox runs it. The iteration axis and evolution action live in `optimizations/self_improvement/` (`records`, `transport`, `coach`, `apply`, `protocol`, `schedule`). Entry point: `scripts/run_rsi_experiment.py` with `--experiment-config configs/experiments/rsi_v{1,2,3}.yaml` (train/dev/test split by task category, `strategy: l1|l1_l2`, `mechanism: online` with `batch_size`/`shuffle`; `--resume` reuses completed streams). See `docs/architecture/rsi_self_improvement.md` (module boundary section) and the README's RSI sections.
- `scripts/` — entry points: `run_agent.py`, `run_benchmark.py`, `run_harbor_task.py`, `run_spreadsheetbench_full.sh`, `run_rsi_experiment.py`, `prepare_spreadsheetbench.py` + `build_spreadsheetbench_image.py` + `prepare_openpyxl_docs.py` (data prep), `run_spreadsheetbench_context_limits.sh`, `export_trajectories.py`.
- `configs/` — `environments/*.yaml` (Harbor environment configs: JobConfig subsets passed through unchanged; `harbor_docker.yaml` task/batch default, `harbor_docker_smoke.yaml` smoke, `harbor_docker_openpyxl_docs.yaml` documentation injection), `agents/*.yaml` (harness, extensions and agent budgets incl. `command_timeout_seconds`; `mini_swe.yaml` local/smoke default, `mini_swe_v2.yaml` adds observation truncation + compaction, `mini_swe_harbor.yaml` Harbor task/batch default, `spreadsheetbench_swe.yaml` SWE baseline on mini_swe, `swe_agent_harbor.yaml` / `swe_agent.yaml` / `swe_agent_ssb.yaml` / `swe_agent_ssb_compact.yaml` for the official `swe_agent` harness), `models/*.yaml` (model transport/request profiles incl. `model.thinking`, extended-context qwen35-9b variants and remote endpoints; default `local_qwen38-27b.yaml`), `prompts/*.yaml` (Jinja prompt templates), `experiments/baseline.yaml` (smoke setup incl. pinned image ID) + `rsi_v{1,2}.yaml` (RSI protocols).
- `datasets/` — Harbor-format task directories (`mini-dataset` 30 tasks across the debugging / financial-model / template categories, `spreadsheetbench-v2` 297 tasks, `test_datasets`); each task has `task.toml` + `instruction.md`.
- `docs/baselines/spreadsheetbench_swe.md` — SWE baseline on mini_swe usage, source provenance and validation boundaries; `docs/baselines/swe_agent.md` — official SpreadsheetBench-2 SWE-agent harness provenance, persistent bash session semantics, dual trajectories, and comparison with `spreadsheetbench_swe.yaml`.
- `docker/spreadsheetbench-v2/` — Dockerfile + local wheels for building the SpreadsheetBench-2 task image; `docker/agent-runner.Dockerfile` is an empty placeholder.
- `third_party/mini-swe-agent/` — pinned upstream submodule, installed editable; never modify it.
- `third_party/swe-agent/` + `third_party/swe-agent.provenance.json` — vendored official SpreadsheetBench-2 `SWE-agent/` checkout (`sweagent==1.1.0`, `swe-rex==1.4.0`, MIT), installed editable; keep pure upstream without personal fork files.
- `results/` — run artifacts, git-ignored (except `.gitkeep`). There is no top-level `jobs/` directory; Harbor job outputs live under each run's `results/<run>/jobs/`.

## Intentionally empty placeholders

Many planned files are **deliberately empty** until their phase starts: everything under `agents/openhands/`, `optimizations/tool_feedback.py`, `optimizations/error_recovery.py`, `optimizations/trajectory_selection.py`, `benchmarks/metrics.py`, `scripts/compare_results.py`, `docker/agent-runner.Dockerfile`, `configs/agents/openhands.yaml`, `configs/benchmarks/{swe_bench,terminal_bench}.yaml`, `configs/experiments/{combined,context_optimized,recovery_optimized}.yaml`, and the tests `tests/unit/test_config.py`, `tests/unit/test_optimizations.py`, `tests/integration/test_openhands.py`. Do not fill them with stub or fake implementations unless asked.

## Architecture rules

- Two execution paths, both using the same unmodified upstream `DefaultAgent` loop:
  - **Local**: `scripts/run_agent.py` → `MiniSweAdapter.run()` with upstream `LocalEnvironment`. This executes model-generated shell commands **on the host** — always pass an explicit `--workdir`. Real benchmarks should use the Harbor container path.
  - **Harbor**: `scripts/run_benchmark.py` / `run_harbor_task.py` → Harbor `Job` with the custom agent `agent_research.benchmarks.harbor_agent:ResearchMiniSweAgent`. The agent loop runs on the host in the project `.venv`, not in the container; each tool call is bridged into the task container by the neutral `HarborExecutor` (sync `execute()` forwarded to async `exec()` via `asyncio.run_coroutine_threadsafe`); mini wraps it as an upstream `LocalEnvironment` (`agents/mini_swe/environment.py`), while `swe_agent` wraps it via `ExecutorDeployment` / `PersistentBashRuntime` (`agents/swe_agent/runtime.py`) running a persistent PTY bash session. The Harbor agent class follows the selected harness (`ResearchMiniSweAgent`/`ResearchMicroAgent`/`ResearchSweAgent`).
- `agents/mini_swe/__init__.py` sets `MSWEA_GLOBAL_CONFIG_DIR`, `MSWEA_SILENT_STARTUP`, and `LITELLM_LOCAL_MODEL_COST_MAP` (the latter also in `common/llm.py`) **before** any `minisweagent`/`litellm` import so upstream's import-time config/cache writes stay in `.cache/`. `agents/swe_agent/__init__.py` likewise sets `SWE_AGENT_TRAJECTORY_DIR`, `SWE_AGENT_LOG_DIR`, `SWE_AGENT_CACHE_DIR`, and `LITELLM_LOCAL_MODEL_COST_MAP` inside `.cache/swe-agent` before any `sweagent`/`swerex`/`litellm` import. Preserve both import orders.
- Submission protocol: the agent prints `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as the first output line; it only counts when the command's return code is 0. The Harbor agent accepts exit statuses `Submitted`, `LimitsExceeded`, and `TimeExceeded` (all still go to the verifier); any other exit status raises.
- MiniSweAdapter binds selected extensions to upstream model, query and execution hooks.
  `context_management` processes outgoing history. `ssb-tools` adds `view_xlsx` and `submit` to native Bash.
- The Harbor adapter requires the task image to provide `/workspace`.

## Benchmark protocol (SpreadsheetBench-2)

- Exploration mode: no benchmark protocol locks, task/image drift checks, or `--benchmark-lock` option. Run the current tasks directly; do not reintroduce protocol freezing unless explicitly requested.
- Each run saves `run_protocol.json` recording the model, agent config hash, budgets, smoke flags, and completion status. These records do not enforce fixed conditions; account for changed data, images, models and budgets when comparing experiments.
- Workbook artifacts are collected from `/mnt/spreadsheet_output` into each trial's `artifacts/workbooks/`.
- Batch runs (`run_spreadsheetbench_full.sh`) isolate per-task failures: a failing task is recorded to `status.json` and the batch continues; a final exit code of 1 means infra/dispatch errors, not early termination.
- Smoke tests use scripted `SmokeModel` responses and artifacts are tagged `engineering_smoke` — they verify engineering, not model capability.

## Model / LLM config

- Model config lives in `configs/models/local_qwen38-27b.yaml` (default) or a selected `--model-config` profile (`model.name/base_url/api_key`). `--model` overrides the name; missing fields fall back to `AGENT_MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` from `.env` (dotenv; already-set env vars win; values may be `${ENV_VAR}` refs). Never commit real keys or serialize them into trajectories/override configs.
- `model.cost_tracking`: `auto` (default) relaxes to `ignore_errors` only for loopback/private-IP endpoints; public endpoints keep strict cost tracking. `cost=0` in results is a placeholder when prices are unknown, not evidence of free inference.
- Request policy: `model.request_timeout` default 300s; `model.retry` default is 20 total attempts with random-exponential backoff 10–120s, retrying only timeouts, connection failures, rate limits, and server errors. SDK-level retries are disabled to avoid stacked retry layers; wall-clock budget still bounds everything.
- Check `common/llm.py:resolve_thinking_config` before selecting a reasoning mode. In the current subject paths, omitting both switches, `model.thinking: null` or `model.thinking: true` leaves the endpoint default in effect. `model.thinking: false` sends only `enable_thinking=false`. The separate `model.enable_thinking` sends the specified boolean explicitly. Use one switch at a time. Audit each role separately. CodeBuddy summaries reuse the subject transport, while RSI coach has its own required boolean and observer settings are independent.

### Featherless Qwen tool calls (2026-12-13)

For Featherless Qwen3.5-4B/9B/27B and Qwen3.8-27B, follow the [diagnosis, request examples and preflight](docs/analysis/featherless-qwen-tool-calling-20261213.md). Apply this guidance only to the tested provider/model combination. Record the intended mode and the actual JSON sent to `/v1/chat/completions`.

| Experiment mode | Required HTTP request body | Evidence and checks |
|---|---|---|
| Explicit OFF | `{"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":false}}` | Verified on 56 InstructExcel expanded tasks across four models (224 trials). |
| Explicit ON with history preservation | `{"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}` | Only a first-call probe per 27B model has passed. Verify the selected model and harness over multiple turns, including forwarding prior reasoning when supported, before claiming preserved history. |
| Endpoint default | Omit `chat_template_kwargs` entirely | Label as default. Never infer explicit ON from `thinking: true` or from a successful tool call. |

- **Implementation boundary.** The stock YAML schema does not accept `model.preserve_thinking`. Both single-flag requests failed the 27B replay. For explicit modes, use a Featherless-scoped request mapping in the experiment copy and verify the serialized body. The historical `offdrop.patch` covers only `thinking: false` in an isolated copy. It does not implement ON. Do not change unrelated providers or silently fall back to a single flag.
- With the report's CodeBuddy mapping active, select ON with `model.enable_thinking: true`, OFF with `model.enable_thinking: false`, or default by omitting both switches. The mapping supplies the matching `preserve_thinking` value. Check that batch children actually load the mapped transport.
- **Before scaling up**, with inference authorized, test each model using a harmless structured call and a real multi-turn Harbor task with `context_management`. Check tool definitions, `message.tool_calls`, matching tool results, file delivery and verifier reward separately. A tool-free summary or final answer can be valid. If a required tool is printed as XML/Markdown only, never execute the text. Diagnose before scaling, keep affected attempts separate and record any reruns. Scripted smoke and HTTP 200 alone cannot verify compatibility.
- Keep the mode fixed across paired arms unless it is the intervention. Check context headroom including retained history, and keep credentials and raw reasoning out of diagnostic logs. Recheck provider behavior on later runs.

## Pinning and environment gotchas

- Versions are pinned exactly in `pyproject.toml` / `uv.lock` (Python `>=3.13,<3.14`). Don't upgrade dependencies or move the submodule commit.
- `uv.lock` must exist at the repo root for `uv run --locked`, `uv sync --locked`, and `uv lock --check`. The current lock was regenerated with `uv lock` on 2026-10-31 after the original was lost: top-level pins are unchanged, but transitive versions were re-resolved, so treat this lock as the reference baseline from now on. If it goes missing again, report that instead of silently regenerating.
- Commits should include `.gitmodules`, the submodule gitlink, `.python-version`, and `uv.lock`.
- The Docker smoke uses an immutable local image ID pinned in `configs/experiments/baseline.yaml` with `pull_policy: never` and `network_mode: none` (Harbor's `network_mode="no-network"` is rejected on this Docker path). On a new machine, load that image first or update the config and re-test.
- Upstream LiteLLM has a known MCP-import issue (litellm#46045). Task images for the in-container `harbor run -a mini-swe-agent` path carry a `UV_CONSTRAINT` pin in their Dockerfile — see the README's 2026-10-29 section before changing those Dockerfiles.
- Disk space on the server is limited; see the [server environment guide](docs/server_environment_guide.md) for the current snapshot and plan capacity before adding containers, images, or datasets.

## Trajectory exports

`src/agent_research/common/trajectory.py` is implemented. Run
`.venv/bin/python scripts/export_trajectories.py --output results/RUN` or
`.venv/bin/python -m agent_research.common.trajectory --output results/RUN`.
Tasks are discovered only from that output directory, without dataset, Docker or model access.
Exports go to `results/RUN/trajectories/<task>.json` with an `index.json`.
Keep all attempts and named rewards; flag missing/corrupt trajectories instead of fabricating them.
Prefer ATIF and fall back to native mini-SWE-agent traces; preserve the selected original JSON object.

## Config composition (2026-10-31)

- Independently select `--agent-config`, `--model-config`, `--prompt-config` in local, Harbor single-task, batch and Docker smoke CLIs.
- Canonical `configs/agents/*.yaml` has agent execution options and environment; `configs/models/*.yaml` has only model; `configs/prompts/*.yaml` has only prompts.system_template/instance_template.
- `common/config.py` composes profiles; `prompts/` validates and applies templates, while upstream DefaultAgent still renders them. Do not alter the pinned upstream checkout; the opt-in SpreadsheetBench baseline may subclass the documented query hook while retaining upstream run/step.
- Defaults: local/smoke agent `mini_swe.yaml`; Harbor task/batch agent `mini_swe_harbor.yaml`; model `local_qwen38-27b.yaml`; prompt `mini_swe_plain.yaml`. The SpreadsheetBench SWE profile selects its prompt via a relative `prompt_config` path.
- Explicit budget flags and `--model` override selected profiles. YAML nonempty model values beat environment/.env, as before.
- Old combined configs remain readable for historical/custom runs and generated Harbor snapshots; explicit separate model/prompt files replace the corresponding inline settings.
- Run metadata records config source paths/hashes; hashes do not introduce runtime locking. Keep credentials out of snapshots/trajectories.
- User requests authorize implementation beyond placeholders. Before future tasks, compare the request with these conventions and report substantive differences before editing; update stale documentation when changing the conventions.

## SpreadsheetBench SWE baseline

The user explicitly authorized implementing this optional baseline without changing the plain
mini profile. Implemented files: `agents/mini_swe/extensions.py`, `agents/mini_swe/spreadsheet_tools.py`,
`prompts/spreadsheetbench.py`, `optimizations/context_management.py`, and `resources/spreadsheetbench_swe/`
(licensed viewer + provenance).
Read `docs/baselines/spreadsheetbench_swe.md` and its source provenance before editing it.
Select `configs/agents/spreadsheetbench_swe.yaml` with the matching prompts and a model declaring
max_input_tokens/max_output_tokens. Preserve original messages; context processing is outbound-only.
Count summary requests in budgets and Harbor/ATIF usage. Do not claim SWE-agent score parity from smoke tests.
Keep licensed source attribution, the unmodified upstream submodule, independent configs and no run locks.

## Run output naming

All four run CLIs default to `results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/`
when --output is absent, using `common/output.py` and Asia/Shanghai time.
Use the selected dataset directory basename (single Harbor task: its parent), selected agent
config stem, and resolved model ID; sanitize path separators. Local free-text and synthetic
smoke runs use documented synthetic dataset names and the actual smoke model ID.
Do not overwrite a same-minute automatic directory or append an unrequested suffix.
Explicit output semantics remain unchanged, including local --output FILE and batch child directories.
Dry-run reports the prospective output without creating it. This is output protection, not a run lock.


## Local Harbor datasets (2026-11-01)

Only run_benchmark.py accepts --dataset DIR (local path, not registry identifiers),
with --workers and --dry-run. It requires either --dataset or generated --smoke.
run_harbor_task.py requires --task and has no dataset/worker/dry-run options.
Shared benchmarks/harbor_dataset.py validates local tasks, resolves profiles,
and dispatches the original single-task launcher in separate subprocesses, with --workers (default 1)
and --dry-run. Keep per-task failure isolation and new-output-directory protection.
Dataset summary.reward_metrics retains all named finite rewards and per-metric scored_tasks;
completed means scored, not passed. Do not impose SpreadsheetBench binary thresholds on generic datasets.
The shell SpreadsheetBench runner retains its specialized summary schema. Output paths and exports
follow the existing conventions. The adapter still requires /workspace; SpreadsheetBench-specific
harness prompts still require workbook paths. Do not add run locks or change pinned dependencies.


## Global command policy and task metrics (2026-11-02)

All implemented execution paths use common/execution.py: command timeouts become tool feedback;
three consecutive command timeouts yield TimeExceeded and permit Harbor verification. Completed
commands (including nonzero exits) reset the counter. The Harbor Docker RuntimeError timeout is
recognized precisely; API timeouts, total budgets and infrastructure errors remain separate.
SpreadsheetEnvironment shares the policy; its legacy max-consecutive-timeout config only accepts 3.
Do not reintroduce profile/model/provider-specific timeout handling or change the upstream loop.
common/task_metrics.py supplies per-task and aggregate summary.json metrics across Python and shell
launchers. Include summary requests in tokens/model_calls, distinguish rounds from model_calls,
count actual attempted tools (excluding setup), preserve all attempts and failure traces. Missing
values remain null with coverage/completeness flags; cache is a subset of input, not added twice.
Preserve the user's no-heartbeat/raw-per-task/timestamped-root logging behavior.


## Benchmark effective config snapshot (2026-11-02)

Python run_benchmark.py --dataset resolves config once at initialization via common/config_snapshot.py.
Every child consumes output/config_snapshot/effective.yaml (complete inline agent/model/prompts/harness,
resolved budgets, model transport and cost policy), never project config profiles. Model.resolved marks
explicit resolved values, including null, so they cannot fall back to changed .env settings. Batch child
environments are copied at initialization; AGENT_RESEARCH_BATCH_SNAPSHOT skips subsequent dotenv loads.
Credentials use batch-specific environment references and are never serialized as plaintext model keys.
Do not add fingerprint locks, hash checks, drift rejection or read-only config enforcement. Existing
source hashes remain provenance only. Dry-run writes nothing. The shell launcher is unchanged.


## Independent tools and context management

`context_management` is decoupled from `ssb-tools` in code so both native-Bash (`mini_swe.yaml`, `mini_swe_v2.yaml`) and `ssb-tools` (`spreadsheetbench_swe.yaml`, `gepa_swe.yaml`) profiles share it across `mini_swe` and `micro`, while serving as a **required base-harness component for all real-inference runs**. `spreadsheetbench_swe.yaml` adds `ssb-tools` for `view_xlsx` and `submit` and selects its spreadsheet prompts with `prompt_config`. Extension-free `mini_swe_harbor.yaml` (still the legacy Harbor CLI default) and bare `micro.yaml` are strictly for offline/scripted Harbor integration smoke or loop-level tests; real-model trials must explicitly pass a `context_management`-enabled profile. Keep tool availability, context sub-policy, and prompt selection independently configurable while keeping `context_management` active in every real run.

## Harness modularization (2026-11-03)

Design: docs/architecture/harness_modularization.md (§7 records the implemented decisions).
Contract agents/base.py is stdlib-only: ExitStatus, StopDecision, capability vocabulary,
HarnessManifest, Executor/Ledger/HarnessAdapter protocols. agents/registry.py maps harness and
extension names to lazy import strings; launchers, benchmarks/ and the shell runner use
registry.load_adapter, never a concrete adapter. One agent YAML = `harness: {name}` plus an ordered
`extensions` list (outermost first); compose_config checks capabilities at config time
(common/composition.py) and errors list the missing capabilities. Legacy `harness.name:
spreadsheetbench_swe` and legacy extension lists (including effective snapshots) are normalized to the independent extensions at load time.
Neutral pool: common/llm.py (profile resolution, RequestPolicy retries, ChatTransport),
common/execution.py (raises StopDecision on the third consecutive timeout), tools/ (function-call
parsing and SpreadsheetBench tools/helper install), prompts/ (observation rendering), and
optimizations/context_management.py (ContextPipeline and extension options). These never
import minisweagent, sweagent, swerex, or a harness package (enforced by tests/unit/test_composition.py,
along with 3-way mutual isolation across mini_swe, micro, and swe_agent).
mini_swe: may override every DefaultAgent hook except run() (user-authorized); its only
neutral → upstream translation is agents/mini_swe/environment.py (StopDecision → upstream
exceptions, executors → LocalEnvironment with _check_finished) plus FormatError in
spreadsheet_tools.py. It does not provide `loop.control`. Use mini_swe when its hooks can express the experiment.
swe_agent: wraps official SpreadsheetBench-2 `sweagent==1.1.0` (`third_party/swe-agent/`), provides
`CAPABILITIES - {"loop.control"}`, uses a persistent PTY Bash session (`runtime.py`) with non-root `/root`
redirection, shares `ContextPipeline`/`gepa_context`/`Ledger`/`ExecutionEnvironment`, and dual-writes
native `.traj` alongside `swe-agent.trajectory.json` (see `docs/baselines/swe_agent.md`).
Reserve the base micro.yaml profile for experiments that need loop-level control. micro (agents/micro/): own
query → parse → execute → check → observe loop (keep it a few hundred lines; features become
sockets), provides all capabilities, and binds the same pool modules. All three write a native chat
trajectory, ATIF trajectory.json and agent/metrics.json through the shared
benchmarks/harbor_agent.py (ResearchMiniSweAgent / ResearchMicroAgent / ResearchSweAgent). Metrics read
metrics.json first, then any agent/*.trajectory.json, then ATIF, then result context.
tests/unit/test_module_parity.py asserts 3-way parity of timeout policy, step limits, context compaction,
summary usage, budget exits, and chat_trajectory_metrics across mini_swe, micro, and swe_agent; keep it passing when changing any harness.
Environment profiles, dataset traits and compare_results remain future work (P3).



## Native SpreadsheetBench-v2 data preparation (2026-11-04)

The converter is implemented in `benchmarks/adapters/spreadsheetbench_v2/`, not the harness registry.
It uses only stdlib, with immutable source snapshots, templates, wheels, license and migration provenance
in `resources/spreadsheetbench_v2/`. Keep the original snapshots unchanged; hashes are provenance only.
`scripts/prepare_spreadsheetbench.py` requires explicit --dataset-root and --output-dir; supports
--task-ids, --limit, --overwrite and --docker-image. Conversion never builds images or invokes models.
`scripts/build_spreadsheetbench_image.py --tasks-dir DIR` builds the generated shared context once.
The existing docker/spreadsheetbench-v2 copy is historical; generated contexts use packaged resources.
Use existing benchmark entry points for execution, pinned Harbor (now 0.25.0); no P3 environment axis is added.
Default tests use tiny fixtures; opt-in generated-task Docker tests also require SSB_V2_DATASET.
See docs/data_preparation/spreadsheetbench_v2.md for commands, scoring and validation boundaries.
This migration preserves the existing datasets, configs, dependencies, upstream submodule and old results.


## Model output cap enforcement (2026-11-04)

`model.max_output_tokens` is now sent as `max_tokens` on every main-call request for all
providers (previously only `anthropic/` models received it, mirroring the SWE-agent source;
OpenAI-compatible endpoints were uncapped and the declared value was metadata only). The cap
is applied with setdefault in `ChatTransport.request`, `SpreadsheetModel._request` and the
plain `CredentialSafeLitellmModel._request`; explicit per-call caps (summary requests) win.
Both mini and micro plain paths read the value from the selected model config; undeclared
fields still send no cap. docs/baselines/spreadsheetbench_swe.md records the change; treat
output-token conditions as changed relative to pre-2026-11-04 runs.


## Environment config (P3, 2026-11-04)

Plan and record: docs/architecture/p3_environment_decoupling.md. Harbor is part of the environment:
its Job/JobPlan/Trial layers create, run, collect artifacts from, retry and delete it. This repo
keeps no environment abstraction. configs/environments/*.yaml are subsets of Harbor JobConfig
(environment, artifacts, retry, attempts/concurrency, timeout multipliers), passed through
unchanged by benchmarks/harbor_environment.py, the only place that builds JobConfig. Launcher-owned
keys (agents, tasks, datasets, jobs_dir, job_name, quiet, source_jobs) are rejected; unknown nested
fields are rejected because Harbor's models silently ignore them. Defaults: harbor_docker.yaml
(task/batch, collects /mnt/spreadsheet_output as workbooks) and harbor_docker_smoke.yaml (smoke).
All Harbor entry points and the shell runner accept --environment-config; batches snapshot it to
config_snapshot/environment.yaml for every child; run_protocol/batch_config/dry-run record its
source and effective values (provenance only, no locks). The per-command timeout is an agent
budget: agent.command_timeout_seconds (legacy environment.timeout is still read; conflicts and
other environment keys are errors). Task content (image, compose, workdir, verifier) stays in
the Harbor task directory. Keep tests/unit/test_harbor_environment.py passing.



## Harbor setup documentation injection (2026-11-04)

Environment profiles now additionally allow project-owned setup.documentation
(enabled/source/target/entrypoint); this is an explicit exception to pure JobConfig passthrough.
benchmarks/harbor_environment.py separates it from Harbor fields and passes it via agent kwargs;
benchmarks/harbor_setup.py supplies shared validation/upload logic, invoked only from the
public ResearchHarborAgent.setup before inference. Enabled setup appends a path hint to the
system template for mini and micro; disabled setup does neither. Python batches copy documents
into config_snapshot/documentation; relative source paths resolve against the environment YAML.
No task/image/dependency edits, automatic downloads or run locks. Source content is caller supplied.
See docs/experiments/openpyxl_documentation.md and tests/unit/test_documentation_setup.py;
RUN_DOCKER_TESTS=1 tests/integration/test_documentation_setup_docker.py covers both harnesses.

## RSI observer recovery (2026-11-16)

Observer formatting/schema failures use bounded output retries and preserve raw attempts. Exhaustion retains the previous full strategy state with an explicit failed_retained_previous record; it must not interrupt online task evaluation or be reported as a successful update. Online --resume reuses completed streams and validated observation calls. Preserve original protocol and append effective resume configuration; do not silently mix budget changes into the original conditions. Partial evaluation streams without complete summaries require separate task-level recovery and must not be rerun implicitly.

## Observation truncation integration (2026-11-16)

context_management.observation_truncation is implemented in the main project and remains disabled when omitted. Preserve full task-local outputs and raw trajectory data; truncate outbound tool messages only. See docs/architecture/observation_truncation.md.

## Context management repositioning (2026-12-07)

`context_management` is a required component of the base harness across all real-inference experiments, not an optional ablation variable (extension-free `mini_swe_harbor.yaml` and bare `micro.yaml` remain strictly for offline/scripted smoke or loop-level tests). For every real-model run, `model.max_input_tokens + model.max_output_tokens` (leaving tokenizer headroom) must fit within the endpoint's actual served context window (e.g., vLLM `--max-model-len`). Any API context-limit / context-window overflow error (provider rejection or `ContextWindowExceededError`) across subject, summary, RSI observer/coach, or GEPA reflector calls is outside the research scope and must never appear; fix the configuration and rerun rather than treating it as a valid outcome.

## SkillOpt context optimization (2026-12-08)

Design: `docs/architecture/skillopt_context_optimization.md`. Clean-room stdlib package `src/skillopt/` (registered alongside `src/gepa/` and `src/rsi/` in `pyproject.toml`, zero `uv.lock` changes) + Harbor bridge `src/agent_research/optimizations/skillopt_context/` (`skillopt_context` extension across `mini_swe`, `micro`, and `swe_agent`, mutually exclusive with `gepa_context`). Entry point: `scripts/run_skillopt_experiment.py` with `configs/experiments/skillopt_v1*.yaml` and `configs/prompts/skillopt_swe{,_standard,_strong}.yaml` (8,400-char cap, protected `SLOW_UPDATE`/`APPENDIX` fences, 128-call budget, `best_skill.md` output); `run_harbor_task.py` and `run_benchmark.py` accept `--skillopt-skill` for `.md`/`.json` deployment and cross-cell evaluation.


## External RSI coach (2026-12-12)

`scripts/run_rsi_experiment.py --rsi-model-config MODEL_YAML` gives the L1 observer and L2 coach an external model; without it RSI stays the subject's self-coach. The corpus whitelist is unchanged (only this cell's own RSI-stream trajectories); `validate_observer_subject(external=True)` checks the source batch against the subject model and records both. `run_protocol.json` records `rsi_model` without the key, `--resume` refuses a different RSI model, and `--wall-time` now sits next to `--steps`. Such a cell measures acceptance of an external coach, not self-coaching; keep the RSI model fixed across compared cells. `model.thinking_style` (`chat_template_kwargs` default, or `deepseek`) selects the reasoning-switch request parameter; DeepSeek ignores chat-template kwargs and counts reasoning inside `max_tokens`, so judges/length fallbacks need the `deepseek` style and `reasoning_budget.mode: total_only`. Protocol: `configs/experiments/rsi_v4_external_coach.yaml` with `configs/models/remote_deepseek_flash_rsi.yaml` (online batch 10, L1 self-consistency n=3, L2 best-of-3). Analysis: `scripts/analyze_rsi_online.py`. See the README section of the same date and docs/architecture/rsi_self_improvement.md ("External observer and coach model").

Thinking-off variant (2026-12-12, user-directed): `configs/experiments/rsi_v5_external_coach_nothink.yaml` sets
`observer.thinking`/`coach.thinking` false and drops `observer.self_consistency`; `coach.best_of_n` stays a protocol
value but L2 runs one candidate (`effective_n == 1`) while thinking is off. Reasoning budgets then send only the
answer allowances (observer 512/2048, coach 2048); DeepSeek receives its native `thinking: {"type": "disabled"}`.
Runs: `results/rsi-external-coach-nothink-20261212/`. Not comparable with thinking-on/n=3 cells.

Results (2026-12-13): the user-specified thinking-off / no-self-consistency protocol completed 30/30 online batches on
both cells (`results/rsi-external-coach-nothink-20261212/`). No detectable treatment effect: binary reward discordant
1:1 (4B) and 0:2 (9B, p=0.5); paired continuous mean +3.32pp [−0.46, +6.99] (4B) and +1.25pp [−2.49, +4.99] (9B).
RSI: 29 evolutions per cell, L1 success 26/29 and 27/29, L2 accepted 22/26 and 21/27; ~91% observer schema
compliance. Three significance perspectives (report §3): all-paired no significant effect; conditional on both
streams delivering, 4B regression accuracy +5.23pp (family CI [+0.29, +11.79], sign test n.s.); delivery rate
overall +3.87pp (p=0.27) / +1.41pp (p=0.74), with 4B's 1-5-evolution dose at +12.86pp (p=0.093).
Tool-error endpoints (report §5.4): guidance (errors per task/per 100 calls) shows no significant change;
repair (format/execution recovery, repeat signatures) is directionally better under RSI (+1.6 to +7.4pp)
but every interval crosses zero. The +7.0pp task-level error incidence in 4B is an exposure effect (more calls),
not worse guidance. Report: docs/analysis/rsi-external-coach-20261212.md.
