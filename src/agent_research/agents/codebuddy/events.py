"""Trial-local tool accounting. Model declaration order is independent of hook arrival."""
from collections import Counter

from agent_research.common.execution import MAX_CONSECUTIVE_TIMEOUTS

PARALLEL_POLICY = {"order": "model_declaration", "threshold": MAX_CONSECUTIVE_TIMEOUTS,
                   "scope": "consecutive_bash_commands_across_batches",
                   "stop": "after_released_batch_before_next_model_request"}


class BatchLedger:
    def __init__(self):
        self.pending = []
        self.seen = set()
        self.consecutive = 0
        self.stop = False
        self.timeouts = []
        self.tools = Counter()
        self.returns = {}

    def release(self, calls, logical_names=None):
        if self.pending or self.stop:
            raise ValueError("Cannot release another CodeBuddy batch")
        names = logical_names or {}
        for call in calls:
            key = call["id"]
            if not key or key in self.seen:
                raise ValueError("Missing or reused CodeBuddy tool call ID")
            self.seen.add(key)
            exec_name = call["function"]["name"]
            self.pending.append((key, exec_name, names.get(key, exec_name)))

    def settle(self, records):
        for key, exec_name, logical_name in self.pending:
            row = records.get(key)
            if row is None:
                raise ValueError(f"Missing terminal CodeBuddy tool hook for {key}")
            self.tools[logical_name] += 1
            if exec_name != "Bash":
                continue
            raw = row.get("tool_response") or {}
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid Bash outcome for {key}")
            self.returns[key] = raw.get("exitCode")
            if raw.get("interrupted") and raw.get("signal") in ("SIGTERM", "SIGKILL"):
                self.consecutive += 1
                self.timeouts.append(key)
                self.stop |= self.consecutive >= MAX_CONSECUTIVE_TIMEOUTS
            elif raw.get("exitCode") is not None or raw.get("signal"):
                self.consecutive = 0
        self.pending = []
