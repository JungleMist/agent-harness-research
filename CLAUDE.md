# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status and scope

Research scaffold for studying agent-harness optimizations. The current phase runs SpreadsheetBench trials and engineering smoke tests with **Harbor 0.25.0 + mini-SWE-agent 2.4.6** (Harbor upgraded from 0.22.0 on 2026-11-04). The README (in Chinese) is the source of truth for the pinned baseline and the record of what has been verified.

Many planned files are **intentionally empty**: `agents/openhands/extensions.py`, everything under `agents/openhands/`, other unimplemented `optimizations/` files, `benchmarks/metrics.py`, `scripts/compare_results.py`, `tests/integration/test_openhands.py`, and other explicitly empty placeholder configs. Model/agent/prompt profiles are implemented. `third_party/software-agent-sdk/` is a placeholder. Don't fill these in with stub or fake implementations unless asked; only the modules the README marks "已实现" (implemented) contain code.

## Commands

Run everything from the repo root with uv (`export PATH="$HOME/.local/bin:$PATH"`, `export UV_CACHE_DIR="$PWD/.cache/uv"`):

```bash
git submodule update --init --recursive   # never use --remote; the submodule commit is pinned to v2.4.6
uv sync --locked
uv lock --check && uv pip check

uv run --locked pytest -q                                   # Docker tests are skipped by default
RUN_DOCKER_TESTS=1 uv run --locked pytest -q                # also runs the real Harbor → Docker → verifier trial
uv run --locked pytest tests/integration/test_mini_swe.py::test_step_limit_is_not_a_success   # single test

uv run --locked python scripts/run_agent.py --smoke         # offline single task (local workdir)
uv run --locked python scripts/run_benchmark.py --smoke     # one Harbor Docker smoke trial
```

There's no linter or formatter configured.

Real inference: copy `.env.example` to `.env` (`AGENT_MODEL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`), then run `scripts/run_agent.py --task ... --workdir <explicit dir> --output ...`. This runs model-generated shell commands **on the host** through the upstream `LocalEnvironment`. Real benchmarks should go through the Harbor container path.

## Architecture

There are two execution paths, and both use the same unmodified upstream `DefaultAgent` loop:

1. **Local path**: `scripts/run_agent.py` calls `MiniSweAdapter.run()` (`src/agent_research/agents/mini_swe/adapter.py`), which builds `DefaultAgent(model, LocalEnvironment, **config["agent"])` from `configs/agents/mini_swe.yaml`. The selected agent/environment YAML is composed with independent model and prompt profiles; the upstream agent receives merged options. See the newest README section for defaults.
2. **Harbor path**: `scripts/run_benchmark.py` generates a smoke task on the fly (task.toml, docker-compose, verifier `tests/test.sh`) under the output dir and runs a Harbor `Job` with the custom agent `agent_research.benchmarks.harbor_agent:ResearchMiniSweAgent`. The mini loop runs **on the host inside the project `.venv`**, not inside the container. `HarborEnvironmentBridge` subclasses `LocalEnvironment` and forwards each synchronous `execute()` to the async Harbor `environment.exec()` with `asyncio.run_coroutine_threadsafe`. The agent loop itself runs in `asyncio.to_thread`. After the run, the native trajectory (`mini-swe-agent.trajectory.json`) is converted to ATIF `trajectory.json` with Harbor's built-in `convert_mini_swe_agent_to_atif`. Exit statuses `Submitted`, `LimitsExceeded`, and `TimeExceeded` allow verifier grading; other statuses raise.

Key details:
- `adapter.py` sets `MSWEA_GLOBAL_CONFIG_DIR`, `MSWEA_SILENT_STARTUP`, and `LITELLM_LOCAL_MODEL_COST_MAP` **before** importing `minisweagent`/`litellm`, so upstream's import-time config and cache writes stay in `.cache/`. Keep that import order.
- `SmokeModel` subclasses `LitellmModel` and overrides only `_query`, returning scripted bash tool calls. This exercises real LiteLLM tool-call parsing, command execution, and submission detection without any API call. Smoke results are engineering checks, not model scores, and every artifact is tagged `engineering_smoke`.
- The agent submits by printing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as the first output line. Upstream's `_check_finished` only honors it when the return code is 0, and the bridge relies on that behavior.
- The Harbor adapter currently requires the task image to provide `/workspace`.
- The Docker smoke uses an immutable local image ID pinned in `configs/experiments/baseline.yaml`, with `pull_policy: never` and `network_mode: none` set in Compose. The network is disabled in Compose because Harbor's `network_mode="no-network"` is rejected on this Docker path. On a new machine, provide that image first or update the config and re-test.

## Constraints

- Versions are pinned exactly in `pyproject.toml` and `uv.lock` (Python 3.13.x). Don't upgrade dependencies or move the submodule casually, and don't edit files under `third_party/mini-swe-agent`.
- Commits should include `.gitmodules`, the submodule gitlink, `.python-version`, and `uv.lock`.
- Everything under `results/` except `.gitkeep` is git-ignored output. Disk space on the server is tight (the root partition is ~87% full with ~239G free, checked 2026-11-04; ~96% before setup), so plan capacity before adding parallel containers or datasets.


## Per-task trajectory exports

`src/agent_research/common/trajectory.py` and `scripts/export_trajectories.py` are implemented.
Use `.venv/bin/python scripts/export_trajectories.py --output results/RUN` or
`.venv/bin/python -m agent_research.common.trajectory --output results/RUN`.
Read tasks and all attempts only from the given results directory. Preserve selected ATIF/native
trajectory JSON, named rewards, exceptions and source paths in `results/RUN/trajectories/<task>.json`;
`index.json` is the authoritative export inventory. No dataset, Docker, model call or run lock is needed.


## Independent config profiles (2026-10-31)

Read the newest README configuration section. `common/config.py` and `prompts/` are implemented.
Use `--agent-config`, `--model-config`, `--prompt-config` across all project run CLIs.
Defaults: local/smoke agent `mini_swe.yaml`; Harbor task/batch agent `mini_swe_harbor.yaml`;
model `models/local_qwen38-27b.yaml`; prompt `prompts/mini_swe.yaml`. Budget CLI overrides are explicit.
Combined runtime snapshots are supported for backward compatibility. Do not add config locks.
Before starting a user task, check alignment with current repository conventions and explain
material differences before editing; explicit user instructions authorize intentional direction changes.


## Optional SpreadsheetBench SWE harness baseline

`agents/mini_swe/extensions.py`, `agents/mini_swe/spreadsheet_tools.py`,
`prompts/spreadsheetbench.py`, and `optimizations/context_management.py` are implemented.
See `docs/baselines/spreadsheetbench_swe.md`. The pinned upstream checkout/run/step remain untouched;
the opt-in baseline uses its query hook and model/environment interfaces. Plain mini defaults remain plain.
Raw trajectories and all summary usage must remain available; engineering checks are not score parity.
Attribution is per component (docs/移植来源审计.md, provenance.json `components`): the compactor,
compact/Qwen profiles and evaluator changes are JungleMist fork additions with no declared license;
viewer, LastNObservations and templates keep the SWE-agent MIT notice. Never label fork additions upstream.


## Output defaults

`common/output.py` supplies `results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/`
for run CLIs without --output, with Asia/Shanghai minute timestamps and safe labels.
Same-minute collisions fail before inference. Preserve explicit output paths and local trajectory-file semantics.
See the newest README section for dataset/agent/model labels; no run locks are added.


## Harbor dataset Python entry points (2026-11-01)

run_benchmark.py --dataset DIR uses benchmarks/harbor_dataset.py;
run_harbor_task.py only accepts --task, never --dataset/--workers/--dry-run; see newest README section. Local Harbor task directories only;
--workers and --dry-run are dataset options. Each task uses the original launcher subprocess,
preserving failure isolation. Generic summary.reward_metrics keeps all named rewards without
assuming binary pass criteria; completed means scored. The shell runner keeps its specialized
SpreadsheetBench summary. Preserve default output naming and no-run-lock conventions.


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


## Bash-only SWE control (2026-11-02)

configs/agents/mini_swe.yaml now selects spreadsheetbench_swe with harness.tools: bash_only,
matching the full SWE profile's execution/context budgets. This is an explicit user-authorized
change from the old plain mini profile. APIs, parsers, token counting and helper installation
must honor that switch. Full SWE defaults still provide bash/view_xlsx/submit. mini_swe prompt
removes unavailable-tool introductions/examples and submits via the bash completion marker;
non-SWE profiles use mini_swe_plain.yaml. Both real SWE variants require declared model token
limits and workbook task context. Generic non-workbook smoke remains an engineering loop check,
not evidence of the SWE ablation. Preserve independent models/prompts and upstream code.


## Harness modularization (2026-11-03)

See AGENTS.md "Harness modularization" and docs/architecture/harness_modularization.md §7.
Harnesses (mini_swe, micro) are selected by `harness.name` in configs/agents/*.yaml with an
ordered `extensions` list; launchers dispatch through agents/registry.py. agents/base.py,
common/llm.py and optimizations/base.py are now implemented. common/, optimizations/, tools/ and
benchmarks/ must not import minisweagent or a harness package; mini's upstream translation lives
in agents/mini_swe/environment.py. micro configs: micro.yaml, micro_spreadsheetbench.yaml.
Keep tests/unit/test_module_parity.py and test_composition.py passing.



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
