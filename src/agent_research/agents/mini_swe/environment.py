"""The only neutral → upstream translation for execution: environments and stop decisions."""
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import LimitsExceeded, Submitted, TimeExceeded

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common.execution import ExecutionEnvironment
from agent_research.tools.spreadsheet import SpreadsheetExecution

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


class SpreadsheetEnvironment(UpstreamStops, SpreadsheetExecution):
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


class HarborEnvironmentBridge(ExecutorEnvironment):
    """Synchronous mini environment backed exclusively by async Harbor exec."""

    def __init__(self, environment, loop, cwd="/workspace", timeout=15):
        from agent_research.benchmarks.harbor_executor import HarborExecutor
        super().__init__(HarborExecutor(environment, loop, cwd=cwd, timeout=timeout))
