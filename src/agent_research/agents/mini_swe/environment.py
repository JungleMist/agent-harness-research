"""The only neutral → upstream translation for execution: environments and stop decisions."""
import base64
import json
from pathlib import Path
import shlex
import time

from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import LimitsExceeded, Submitted, TimeExceeded

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common.execution import ExecutionEnvironment, is_command_timeout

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


class WorkbookRepairEnvironment(ExecutorEnvironment):
    """Intercept one submission, permit one bash repair, then finalize deterministically."""

    def __init__(self, executor, instruction, *, input_path="/mnt/spreadsheet_data/input.xlsx",
                 output_path="/mnt/spreadsheet_output/output.xlsx", helper_dir=None):
        super().__init__(executor)
        self.input_path = input_path
        self.output_path = output_path
        self.audit_dir = str(Path(output_path).parent / "r_arm")
        self.helper_dir = helper_dir or "/tmp/agent-research-workbook-repair"
        self.checker_path = str(Path(__file__).resolve().parents[2] / "resources/atomic_workbook_checker.py")
        self.installed = False
        self.repair_pending = False
        self.repair_started = False
        self.terminal_decision = None
        self.state = {
            "schema_version": "post-submission-one-repair-v1",
            "status": "initial",
            "instruction_sha256": __import__("hashlib").sha256(instruction.encode()).hexdigest(),
            "input_path": input_path,
            "output_path": output_path,
            "baseline_calls_at_v1_submit": None,
            "repair_queries_started": 0,
            "repair_queries_completed": 0,
            "repair_actions_executed": 0,
            "repair_request_attempts": 0,
            "checker_execution_count": 0,
            "internal_execution_count": 0,
            "selected_version": None,
            "fallback_reason": None,
        }
        self.instruction = instruction

    def _internal(self, command):
        self.state["internal_execution_count"] += 1
        result = self.executor.execute({"command": command})
        if result.get("returncode") != 0:
            raise RuntimeError("Workbook repair internal command failed: " + result.get("output", "")[:800])
        return result

    def _install(self):
        if self.installed:
            return
        files = {
            "atomic_workbook_checker.py": Path(self.checker_path).read_text(),
            "instruction.md": self.instruction,
        }
        payload = base64.b64encode(json.dumps(files).encode()).decode()
        program = (
            "import base64,json,pathlib; "
            f"p=pathlib.Path({self.helper_dir!r}); p.mkdir(parents=True,exist_ok=True); "
            f"pathlib.Path({self.audit_dir!r}).mkdir(parents=True,exist_ok=True); "
            f"files=json.loads(base64.b64decode({payload!r})); "
            "[(p/name).write_text(text) for name,text in files.items()]"
        )
        self._internal(shlex.join(["python3", "-I", "-c", program]))
        self.installed = True
        self.state["checker_sha256"] = __import__("hashlib").sha256(Path(self.checker_path).read_bytes()).hexdigest()
        self._persist()

    def _persist(self):
        payload = base64.b64encode(json.dumps(self.state, ensure_ascii=False, allow_nan=False).encode()).decode()
        program = (
            "import base64,pathlib; "
            f"p=pathlib.Path({self.audit_dir!r}); p.mkdir(parents=True,exist_ok=True); "
            f"(p/'state.json').write_bytes(base64.b64decode({payload!r}))"
        )
        self._internal(shlex.join(["python3", "-I", "-c", program]))

    def _snapshot(self, version):
        source = Path(self.output_path)
        destination = f"{self.audit_dir}/{version}.xlsx"
        program = (
            "import hashlib,json,pathlib,shutil; "
            f"s=pathlib.Path({str(source)!r}); d=pathlib.Path({destination!r}); "
            "result={'exists':s.is_file()}; "
            "shutil.copy2(s,d) if result['exists'] else None; "
            "result.update(sha256=hashlib.sha256(d.read_bytes()).hexdigest()) if result['exists'] else None; "
            "print(json.dumps(result))"
        )
        result = self._internal(shlex.join(["python3", "-I", "-c", program]))
        metadata = json.loads(result["output"].strip().splitlines()[-1])
        self.state[f"{version}_snapshot"] = metadata
        return metadata

    def _check_version(self, version):
        report = f"{self.audit_dir}/{version}-report.json"
        command = shlex.join([
            "python3", "-I", f"{self.helper_dir}/atomic_workbook_checker.py",
            "--instruction-file", f"{self.helper_dir}/instruction.md",
            "--input", self.input_path, "--output", self.output_path, "--report", report,
        ])
        result = self._internal(command)
        self.state["checker_execution_count"] += 1
        summary = json.loads(result["output"].strip().splitlines()[-1])
        self.state[f"{version}_check"] = summary
        return summary

    def _restore_v1(self, reason):
        program = (
            "import hashlib,json,pathlib,shutil; "
            f"v1=pathlib.Path({self.audit_dir + '/v1.xlsx'!r}); out=pathlib.Path({self.output_path!r}); "
            "shutil.copy2(v1,out); print(json.dumps({'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))"
        )
        result = self._internal(shlex.join(["python3", "-I", "-c", program]))
        self.state["restored_output"] = json.loads(result["output"].strip().splitlines()[-1])
        self.state["selected_version"] = "V1"
        self.state["fallback_reason"] = reason

    def note_baseline_call(self, n_calls):
        if not self.repair_pending and self.terminal_decision is None:
            self.state["baseline_calls_at_v1_submit"] = n_calls

    def begin_repair_query(self, n_calls, request_attempts=0):
        if not self.repair_pending or self.repair_started or self.terminal_decision is not None:
            raise RuntimeError("A second or premature repair query is forbidden")
        self.repair_started = True
        self.state["status"] = "repair_query_started"
        self.state["repair_queries_started"] = 1
        self.state["repair_query_started_at"] = time.time()
        self.state["baseline_calls_at_v1_submit"] = n_calls
        self.state["request_attempts_before_repair"] = request_attempts
        self._persist()

    def complete_repair_query(self, request_attempts=0):
        self.state["repair_queries_completed"] = 1
        self.state["repair_request_attempts"] = max(0, request_attempts - self.state["request_attempts_before_repair"])
        self.state["repair_query_completed_at"] = time.time()
        self._persist()

    def _finish(self, version, reason=None):
        if self.terminal_decision is not None:
            return self.terminal_decision
        self.state["status"] = "completed"
        self.state["selected_version"] = version
        self.state["fallback_reason"] = reason
        self.state["completed_at"] = time.time()
        self._persist()
        self.terminal_decision = dict(self.state)
        return self.terminal_decision

    def _begin_v1(self):
        self._install()
        self._snapshot("v1")
        check = self._check_version("v1")
        self.state["status"] = "v1_checked"
        self._persist()
        if check["status"] != "fail":
            reason = "v1_" + check["status"]
            self._finish("V1", reason)
            return None
        self.repair_pending = True
        self.state["status"] = "awaiting_repair"
        self.state["feedback"] = check.get("feedback")
        self._persist()
        return check.get("feedback")

    def finalize_repair(self, *, interrupted_reason=None):
        """Idempotently select readable V2, or restore V1 after interruption."""
        if self.terminal_decision is not None:
            return self.terminal_decision
        self.repair_pending = False
        if interrupted_reason is not None:
            self._restore_v1(interrupted_reason)
            return self._finish("V1", interrupted_reason)
        self._snapshot("v2")
        check = self._check_version("v2")
        if check["status"] in {"missing_output", "invalid_output"}:
            self._restore_v1("v2_" + check["status"])
            return self._finish("V1", "v2_" + check["status"])
        # Deliberately submit a readable V2 even when its deterministic check fails.
        return self._finish("V2", "v2_" + check["status"])

    def _check_finished(self, output):
        try:
            super()._check_finished(output)
        except Submitted:
            if self.terminal_decision is not None:
                raise
            feedback = self._begin_v1()
            if feedback is None:
                raise
            output.update(
                output=json.dumps(feedback, ensure_ascii=False),
                returncode=1,
                exception_info="",
            )

    def execute(self, action, cwd="", *, timeout=None):
        if not self.repair_started or self.terminal_decision is not None:
            return super().execute(action, cwd=cwd, timeout=timeout)
        if action.get("tool") != "bash":
            self.finalize_repair(interrupted_reason="repair_action_not_bash")
            return {"output": "Repair requires exactly one bash action; retaining V1.", "returncode": 1, "exception_info": ""}
        if self.state["repair_actions_executed"]:
            raise RuntimeError("A second repair action is forbidden")
        self.state["repair_actions_executed"] = 1
        self.state["status"] = "repair_action_started"
        self._persist()
        try:
            result = self.executor.execute(action, cwd=cwd, timeout=timeout)
        except Exception as error:
            if not is_command_timeout(error):
                raise
            self.finalize_repair(interrupted_reason="repair_action_timeout")
            return {"output": "Repair action timed out; restored V1.", "returncode": -1,
                    "exception_info": str(error), "extra": {"timed_out": True}}
        self.finalize_repair()
        return result

    def serialize(self):
        result = super().serialize()
        result.setdefault("info", {})["post_submission_repair"] = dict(self.state)
        return result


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
