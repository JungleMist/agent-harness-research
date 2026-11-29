"""The only neutral → upstream translation for execution: environments and stop decisions."""
import json
from pathlib import Path

from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import LimitsExceeded, Submitted, TimeExceeded

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common.execution import ExecutionEnvironment

UPSTREAM_STOPS = {ExitStatus.SUBMITTED: Submitted, ExitStatus.LIMITS_EXCEEDED: LimitsExceeded,
                  ExitStatus.TIME_EXCEEDED: TimeExceeded}


def upstream_stop(decision: StopDecision):
    return UPSTREAM_STOPS[decision.status](*decision.messages)


class UpstreamStops:
    """Re-raise neutral stop decisions as the upstream exceptions DefaultAgent.run() handles."""

    def execute(self, action, cwd="", *, timeout=None):
        try:
            return super().execute(action, cwd=cwd, timeout=timeout)
        except StopDecision as decision:
            raise upstream_stop(decision) from None


class MiniExecutionEnvironment(UpstreamStops, ExecutionEnvironment):
    pass


class ExecutorEnvironment(LocalEnvironment):
    """Upstream environment over any neutral executor, keeping upstream submission detection."""

    def __init__(self, executor):
        super().__init__(cwd=executor.config.cwd, timeout=executor.config.timeout)
        self.executor = executor

    def execute(self, action, cwd="", *, timeout=None):
        output = self.executor.execute(action, cwd=cwd, timeout=timeout)
        self._check_finished(output)
        return output

    def cancel(self):
        self.executor.cancel()


class CoachSubmissionEnvironment(ExecutorEnvironment):
    """Return a schema diagnostic to the same coach before accepting its completion marker."""

    def __init__(self, executor, reminders, reminder_log=None):
        super().__init__(executor)
        self.reminders = reminders
        self.reminder_log = Path(reminder_log) if reminder_log else None
        self.repairs = json.loads(self.reminder_log.read_text()) if self.reminder_log and self.reminder_log.exists() else []

    def _check_finished(self, output):
        try:
            super()._check_finished(output)
        except Submitted:
            if len(self.repairs) >= self.reminders:
                raise  # The authoritative Harbor verifier scores the last submission.
            result = self.executor.execute({"command": "python -I /workspace/rsi_schema.py "
                "/mnt/spreadsheet_output/candidate.json /workspace/evidence.json"})
            if result["returncode"] == 0:
                raise
            if result["returncode"] != 1 or "Rejected L2 candidate:" not in result["output"]:
                raise RuntimeError("Could not validate the coach submission: " + result["output"][:240])
            reason = result["output"][:480].strip()
            self.repairs.append(reason)
            if self.reminder_log:
                pending = self.reminder_log.with_suffix(".tmp")
                pending.write_text(json.dumps(self.repairs, ensure_ascii=False, indent=2) + "\n")
                pending.replace(self.reminder_log)
            output.update(output=f"{reason}. Correct candidate.json and submit again "
                          f"(reminder {len(self.repairs)}/{self.reminders}).", returncode=1)

    def serialize(self):
        result = super().serialize()
        result["info"]["coach_format_reminders"] = list(self.repairs)
        return result


class HarborEnvironmentBridge(ExecutorEnvironment):
    """Synchronous mini environment backed exclusively by async Harbor exec."""

    def __init__(self, environment, loop, cwd="/workspace", timeout=15):
        from agent_research.benchmarks.harbor_executor import HarborExecutor
        super().__init__(HarborExecutor(environment, loop, cwd=cwd, timeout=timeout))
