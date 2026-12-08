# Recoverable observation truncation

Opt in under the `context_management` extension:

```yaml
observation_truncation:
  enabled: true
  max_tokens: 4096
  head_ratio: 0.6
  preserve_error_context: true
```

Default is disabled. It works with native Bash on mini_swe and micro and with ssb-tools.
No Harbor configuration is involved. No new tools or ablation profiles are added.

## Processing and recovery

When enabled, captured nonempty execution output is saved as a unique UTF-8 file in
`/tmp/agent-observation-<uuid>.txt` in the task execution environment. Writes use bounded
base64 chunks; the original command is never rerun. Only successful writes publish a path.
Archive operations are harness overhead, not agent tool attempts. They consume wall time.
All nonempty outputs are archived, including small ones, to avoid tokenizer coupling at
execution time. Storage and container exec overhead therefore need measurement in experiments.
Files last for the lifetime of the task environment; raw trajectory output persists separately.
Archive failure is recorded in `extra.observation_archive_error`; no new preview truncation
is applied without a recoverable copy. The historical character renderer can still apply
on this failure path, and the normal context-window policy remains in force.

Only outbound copies are truncated, after LastNObservations and before compaction.
Successful archive metadata bypasses legacy prompt-level character truncation, so selection
starts from complete output. Task/system messages and tool call IDs are unchanged.
The model counter checks the complete preview including retrieval instructions; its single
user-message count includes transport/tool overhead and is conservative. This is a model
counter budget, not a provider-tokenization guarantee. Final context checks still apply.

Head/tail selection retains complete output lines and identifies omitted line intervals.
Excel viewer metadata and Row labels are retained when they fit; output line numbers are
explicitly distinct from worksheet row numbers. No arbitrary Bash output is parsed as Excel.
Traceback blocks and failure tails receive priority within the same budget. This is a heuristic,
not a guarantee that every error or relevant cell is visible. An oversized single line is
explicitly marked INCOMPLETE text/formula, with original character-prefix offsets.

The preview tells the agent to use existing Bash with `sed -n 'START,ENDp' FILE`, or Python
UTF-8 character slicing for wide lines. This supports exact recovery even for columns that
view_xlsx cannot select directly. Do not rerun a mutating command merely to recover its output.
A repeated broad read can be truncated again; use smaller ranges. The complete artifact and
raw trajectory remain unchanged. Model summaries may omit artifact paths or diagnostics;
truncation does not guarantee the agent chooses to retrieve the necessary information.

## Records and compatibility

`info.context_management.observation_truncation` records each displayed truncation, token
counts, retained output lines and artifact path. `first_display` distinguishes unique outputs
from repeated presentation. Native `extra.raw_output`, return codes and submission detection
remain unchanged; RSI can continue collecting errors from raw outputs.

No LLM summarizer is added by this feature. Compaction retains its existing independent budget.
Baseline `context_management` (outbound observation window plus compaction) is a required base-harness
component enabled on both control (`mini_swe.yaml`) and treatment (`mini_swe_v2.yaml`) arms, and any
API context-limit error is outside the research scope and must never occur on either arm. Evaluate
enabling `observation_truncation` strictly as an incremental sub-policy within `context_management`
(never against an unmanaged context): measure paired scores, model input tokens, extra reads,
wall time, archive overhead and budget exhaustion together.

## Integration (2026-11-16)

The previously isolated implementation is now integrated into the main project. Existing profiles remain unchanged; configs/agents/mini_swe_v2.yaml explicitly enables truncation. RSI observer recovery remains independent. No live experiment was started during integration.
