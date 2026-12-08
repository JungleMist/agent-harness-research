# SpreadsheetBench SWE-agent modified-fork feature baseline on mini-SWE-agent

This is an opt-in harness-feature reproduction of a **modified personal fork**, not of the
official SpreadsheetBench-2 upstream harness as-is. It is also not a claim of identical trajectories,
model scores, historical dataset preprocessing, or total SWE-agent behavior.
The ordinary mini profiles keep using the upstream DefaultAgent unchanged.
The new profile subclasses its documented `query` hook and implements the model/environment
interfaces; upstream `run`, `step`, format-error handling, saves and the third-party checkout are untouched.

Source: JungleMist's modified SpreadsheetBench-2 fork, local checkout
`/home/sujunhang/excel_benchmark/SpreadsheetBench-2`, commit
`418dc0100494a8d0c89f70b9820f6b949f2ac746`, specifically `spreadsheet.yaml` plus
`spreadsheet_compact.yaml`. Upstream comparison uses the same checkout's `upstream` remote
at `5842db8`. Source file hashes, per-file upstream/fork status, per-component origins and
adaptations are shipped in `src/agent_research/resources/spreadsheetbench_swe/provenance.json`;
these hashes record provenance and never lock execution.

Attribution is component-specific (detailed audit: `docs/移植来源审计.md`):

- **Fork additions by JungleMist** (not SpreadsheetBench-2 upstream): the context compactor
  and emergency compaction (`85965d8`, threshold refinement `8def7f0`), full-request token
  counting and summary requests (`85965d8`), the `spreadsheet_compact.yaml` profile
  (`a6c0d0c`), the Qwen model profile and the compaction-enabled main-call output cap.
  No separate license has been declared for these fork additions.
- **Upstream code under the SWE-agent MIT license** (`resources/spreadsheetbench_swe/LICENSE.SWE-agent`):
  the byte-identical `view_xlsx` viewer, tool configs/schemas, LastNObservations, prompt and
  observation templates, timeout behavior and the retry policy reference.
- **Target integration** written for this project: mini/micro bridging, `ContextPipeline`,
  parser/validation, request policy, ledger/ATIF accounting and the global execution policy.

## Select the baseline

From `/home/sujunhang/agent-harness-research`:

```bash
.venv/bin/python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 --output results/ssb-swe-baseline \
  --agent-config configs/agents/spreadsheetbench_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml \
  --prompt-config configs/prompts/spreadsheetbench_swe.yaml

scripts/run_spreadsheetbench_full.sh --dataset datasets/spreadsheetbench-v2 \
  --output results/ssb-swe-full --workers 4 \
  --agent-config configs/agents/spreadsheetbench_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml \
  --prompt-config configs/prompts/spreadsheetbench_swe.yaml
```

Add `--dry-run` to the batch command to inspect settings without inference. Add `--smoke`
to the single-task command to run a scripted engineering check: it inspects and copies the
input, then submits. It does **not** solve the task and its reward is not a model score.
The plain `run_benchmark.py --smoke` task has no workbook and is for the plain mini profile;
use the converted spreadsheet task above for this baseline's tool smoke.

The agent profile selects its spreadsheet prompts through `prompt_config`. The CLI can override this path.
A custom prompt profile must include the observation templates required by this harness.
Keep model transport/credentials separate. The selected model must declare positive
`max_input_tokens` and `max_output_tokens`. The provided 32000/4000 values reproduce the fork's
configuration (added in `85965d8`); they do not probe the endpoint's actual capacity.
The declared `max_output_tokens` is sent as `max_tokens` on every main call regardless of
provider (2026-11-04 change in this project). This matches the documented fork baseline:
with compaction enabled, fork `agents.py` sets
`completion_kwargs["max_tokens"] = model.model_max_output_tokens` for every provider
(cap wiring from `85965d8`, this form from `8def7f0`). An earlier version of this document
said the source capped only `anthropic/` main calls; that may describe plain upstream without
the fork compaction path, but not the fork baseline documented here. Whether this
project's main calls were capped before 2026-11-04 cannot be reconstructed from its single
initial commit; the README's 2026-11-04 entry records the observed gap. Summary calls always
set their own token cap.

## Reproduced features

| Feature | Source behavior and mini implementation |
|---|---|
| Tools | Existing `bash` plus the two added bundle tools, `view_xlsx` and `submit`; three separate function schemas, exactly one call per response. The source prompt's “four tools” typo is corrected to “three”. |
| Workbook reader | Licensed original `view_xlsx` script; list visible sheets, show raw formulas/values, optional sheet and row bounds, preserve its name-matching and default behaviors. |
| Submission | No-argument `submit`; mini's successful-return/first-line submission marker replaces SWE-agent's marker. Existing artifacts are still scored by Harbor. |
| Prompt injection | Source system/task/workflow prompts; `instruction`, `spreadsheet_path`, `output_path` derive only from task-visible `instruction.md` text, never verifier config or golden files. |
| Observations | Source empty-output warning and 10000-character head/tail truncation. Complete execution output remains in each tool message's `extra.raw_output`. |
| Timeouts | Configured command timeout, warning feedback, reset after a completed command, exit after three consecutive timeouts; maps to mini `TimeExceeded` so Harbor can grade existing output. |
| History | Upstream LastNObservations (selected by the fork's compact profile) with n=3/polling=1, retaining its first-observation exemption and keep/remove tags. Only the outgoing context changes. |
| Compaction | Stateful fork-added algorithm (not upstream): trigger at 80% of declared model input tokens, retain 3 recent completed steps, summaries up to 1200 tokens, 12000-token chunking, prior-memory updates. |
| Emergency | Fork-added pair-preserving eviction and observation/reasoning elision, once after API context rejection; fixed system/task context is retained or the run exits. |
| Summary API | Same model/endpoint, no tools/tool_choice, normal credential-safe timeout/retry/deadline handling. Calls, tokens and cost are included in total usage. |

The summary preserves workbook paths, sheet/cell coordinates, formulas, edits, verification,
remaining work and uncertainty, and treats tool output as data. Failed summaries explicitly
mark omitted earlier steps, as in the fork compactor. Budget/deadline exits are not converted into successful
summaries. The default 50 model-call budget includes summary requests, so it can yield fewer
than 50 tool actions. Costs of unknown-price models remain unavailable rather than “free”.

## Modules and evidence

- `agents/mini_swe/extensions.py`: independent context and tool bindings and deterministic smoke.
- `agents/mini_swe/spreadsheet_tools.py`: schemas, parser and environment dispatch; common/execution.py supplies the global timeout policy.
- `prompts/spreadsheetbench.py`: task-visible template variables.
- `optimizations/context_management.py`: independent context extension with the ported fork compactor and upstream LastNObservations.
- `tools/spreadsheet.py`: `ssb-tools` registers the two workbook tools, `view_xlsx` and `submit`.
- `resources/spreadsheetbench_swe/`: MIT-licensed upstream viewer, SWE-agent license, component-level provenance.

Native trajectories retain raw messages, full tool output, summary usage, context events,
model-facing request hashes/token estimates/covered-step counts and memory snapshots.
Harbor/ATIF totals include summary requests without pretending those requests were tool steps.
The existing per-task trajectory exporter preserves this data.

Environment helpers are installed into a unique task-local temporary directory, without pip,
image rebuilds or host-global commands. The execution image must already provide Python3 and
openpyxl (the existing SpreadsheetBench Harbor image does). Local mode needs them in its chosen
execution environment too. The mini backend still uses isolated command subprocesses, not the
persistent SWE-ReX shell: shell `cd`/exports do not persist between independent tool calls.
Native mini format-error retry and cancellation handling also remain framework-specific.
These differences and the Harbor conversion/scorer mean score parity requires a separate
controlled model evaluation; engineering tests alone cannot establish it.

Tests:

```bash
.venv/bin/pytest -q tests/unit/test_spreadsheet_baseline.py tests/integration/test_spreadsheet_baseline_harbor.py
RUN_DOCKER_TESTS=1 .venv/bin/pytest -q
```


## Validation on 2026-10-31

- Full suite: `RUN_DOCKER_TESTS=1 .venv/bin/pytest -q` → **74 passed**.
- Source comparison: three schemas exactly match source ToolConfig output; five compactor
  scenarios and four LastNObservations scenarios match source outputs, prompts and events.
  Evidence: `results/baseline-source-parity-9fdb4d17/parity.json`.
- Real Harbor spreadsheet smoke: `results/pytest-spreadsheet-baseline-3c9b1357/`;
  `exception_info=null`, `Submitted`, all three function names, list/content inspection,
  output workbook artifacts, and valid native/ATIF trajectories.
  The script copies the unchanged input, yielding reward=0/regression=1/modification=0;
  this is expected engineering evidence, not a model capability result.
- Batch dry-run over the four-task mini dataset confirms automatic prompt selection and
  budgets 50 model calls / 1700 seconds / 60-second commands.
- No real model API call or model benchmark was performed. Summary transport/billing,
  forced compaction and API context-rejection retry were verified with controlled responses.


## Global policy update (2026-11-02)

Command timeout handling now lives in common/execution.py and applies to every implemented profile,
not only this baseline. It also recognizes the Harbor Docker RuntimeError timeout (same text in 0.22 and 0.25). Three consecutive
timeouts yield TimeExceeded, including the final timeout observation in the saved trace; a completed
command resets the count. The retained max_consecutive_execution_timeouts field only accepts 3.
Tool setup is excluded from actual model tool-call counts. Summary tokens/calls remain included in
common/task_metrics.py's task and batch summary.json metrics; see the latest README for field definitions.


## Agent profiles

`mini_swe.yaml` uses native Bash with generic prompts and the shared `context_management`
extension. The SpreadsheetBench reproduction profile composes the same context extension
with `ssb-tools` on the mini-SWE-agent harness. It explicitly selects the workbook prompts,
including the original spreadsheet summary instruction. Archived `tools: bash_only` profiles
remain readable through the legacy configuration translation. Compare tool effects with
matching prompts, tool-call rules, budgets, data and context settings.

**2026-12-07 positioning:** Across the repository, `context_management` is a required component of
every real-inference base harness rather than an optional on/off ablation intervention. Always pair
it with `model.max_input_tokens + max_output_tokens` calibrated within the served endpoint's
actual context window so compaction triggers proactively; any API context-limit error or
`ContextWindowExceededError` is outside the research scope and must never occur in valid runs
(the fork-ported post-rejection emergency shrink is solely a last-resort safeguard for tokenizer
estimation drift).
