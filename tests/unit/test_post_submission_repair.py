import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()
from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill
from minisweagent.exceptions import FormatError, Submitted

from agent_research.agents.mini_swe.environment import WorkbookRepairEnvironment
from agent_research.agents.mini_swe.extensions import RepairDefaultAgent


INSTRUCTION = "On sheet Data, make A1 bold (true) and apply solid yellow (#FFFF00) fill while preserving font name, size, color, borders, alignment, number format, and Summary formulas."
MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"


class FakeExecutor:
    def __init__(self):
        self.config = SimpleNamespace(cwd="", timeout=20)
        self.commands = []

    def execute(self, action, cwd="", *, timeout=None):
        command = action["command"]
        self.commands.append(command)
        if command.strip() == "submit":
            return {"output": MARKER, "returncode": 0, "exception_info": ""}
        if "TIMEOUT" in command:
            raise RuntimeError("Command timed out after 1 seconds")
        command = command.replace("python3 -I ", f"{sys.executable} ")
        if command.startswith("python3 "):
            command = sys.executable + command[len("python3"):]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path.endswith(".whl"))
        result = subprocess.run(command, shell=True, text=True, capture_output=True, env=env, timeout=20)
        return {"output": result.stdout + result.stderr, "returncode": result.returncode, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return kwargs

    def serialize(self):
        return {"info": {}}

    def cancel(self):
        pass


def make_workbooks(tmp_path):
    source = tmp_path / "input.xlsx"
    output = tmp_path / "output.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet["A1"] = "target"
    sheet["B1"] = 4
    summary = book.create_sheet("Summary")
    summary["B2"] = "=Data!B1*2"
    book.save(source)
    book.save(output)
    return source, output


def correct_command(output):
    return (
        "python3 -c \"from openpyxl import load_workbook; from openpyxl.styles import PatternFill; "
        "from copy import copy; "
        f"wb=load_workbook({str(output)!r}); c=wb['Data']['A1']; "
        "f=copy(c.font); f.bold=True; c.font=f; c.fill=PatternFill('solid',fgColor='FFFF00'); "
        f"wb.save({str(output)!r})\""
    )


def controller_for(tmp_path, executor=None):
    source, output = make_workbooks(tmp_path)
    controller = WorkbookRepairEnvironment(
        executor or FakeExecutor(), INSTRUCTION,
        input_path=str(source), output_path=str(output), helper_dir=str(tmp_path / "helper"),
    )
    return controller, source, output


def reject_v1(controller):
    output = {"output": MARKER, "returncode": 0, "exception_info": ""}
    controller._check_finished(output)
    assert output["returncode"] == 1
    assert controller.repair_pending
    assert output["output"]
    return json.loads(output["output"])


def test_v1_success_passes_without_repair(tmp_path):
    controller, _, output = controller_for(tmp_path)
    executor = controller.executor
    executor.execute({"command": correct_command(output)})
    with pytest.raises(Submitted):
        controller._check_finished({"output": MARKER, "returncode": 0})
    assert controller.state["selected_version"] == "V1"
    assert controller.state["fallback_reason"] == "v1_pass"
    assert controller.state["repair_queries_started"] == 0
    assert Path(controller.audit_dir, "v1-report.json").is_file()


def test_failed_v1_triggers_once_and_readable_v2_pass_is_selected(tmp_path):
    controller, _, output = controller_for(tmp_path)
    feedback = reject_v1(controller)
    assert feedback["issues"]
    controller.begin_repair_query(3)
    controller.complete_repair_query()
    controller.execute({"tool": "bash", "command": correct_command(output)})
    assert controller.state["selected_version"] == "V2"
    assert controller.state["v2_check"]["status"] == "pass"
    assert controller.state["repair_actions_executed"] == 1
    before = dict(controller.state)
    controller.finalize_repair()
    assert controller.state == before
    with pytest.raises(RuntimeError, match="second or premature"):
        controller.begin_repair_query(4)


def test_readable_v2_is_selected_even_when_recheck_fails(tmp_path):
    controller, _, output = controller_for(tmp_path)
    reject_v1(controller)
    controller.begin_repair_query(3)
    command = (
        "python3 -c \"from openpyxl import load_workbook; from copy import copy; "
        f"wb=load_workbook({str(output)!r}); c=wb['Data']['A1']; "
        "f=copy(c.font); f.bold=True; c.font=f; "
        f"wb.save({str(output)!r})\""
    )
    controller.execute({"tool": "bash", "command": command})
    assert controller.state["selected_version"] == "V2"
    assert controller.state["v2_check"]["status"] == "fail"
    assert load_workbook(output)["Data"]["A1"].font.bold


def test_unreadable_v2_restores_exact_v1_and_timeout_does_not_retry(tmp_path):
    for command, reason in (("python3 -c \"open(%r,'w').write('bad')\"" , "v2_invalid_output"), ("TIMEOUT", "repair_action_timeout")):
        case = tmp_path / reason
        case.mkdir()
        controller, _, output = controller_for(case)
        reject_v1(controller)
        v1_hash = hashlib.sha256(output.read_bytes()).hexdigest()
        controller.begin_repair_query(3)
        if reason == "v2_invalid_output":
            command = command % str(output)
        controller.execute({"tool": "bash", "command": command})
        assert controller.state["selected_version"] == "V1"
        assert controller.state["fallback_reason"] == reason
        assert hashlib.sha256(output.read_bytes()).hexdigest() == v1_hash
        assert controller.state["repair_actions_executed"] == 1


def test_invalid_repair_action_retains_v1_without_bash(tmp_path):
    controller, _, _ = controller_for(tmp_path)
    reject_v1(controller)
    controller.begin_repair_query(3)
    controller.execute({"tool": "submit", "command": "submit"})
    assert controller.state["selected_version"] == "V1"
    assert controller.state["repair_actions_executed"] == 0


class SubmitThenFormatModel:
    def __init__(self):
        self.calls = 0

    def get_template_vars(self):
        return {}

    def format_message(self, **kwargs):
        return kwargs

    def query(self, messages):
        self.calls += 1
        if self.calls > 1:
            raise FormatError({"role": "user", "content": "bad repair format", "extra": {"cost": 0.0}})
        action = {"tool": "submit", "command": "submit", "tool_call_id": "initial-submit", "arguments": {}}
        return {"role": "assistant", "content": "", "tool_calls": [], "extra": {"actions": [action], "cost": 0.0}}

    def format_observation_messages(self, message, outputs, template_vars=None):
        action = message["extra"]["actions"][0]
        return [{"role": "tool", "tool_call_id": action["tool_call_id"], "content": outputs[0]["output"], "extra": {}}]

    def serialize(self):
        return {"info": {}}


def test_repair_format_error_finishes_v1_without_a_third_query(tmp_path):
    controller, _, output = controller_for(tmp_path)
    original_hash = hashlib.sha256(output.read_bytes()).hexdigest()
    model = SubmitThenFormatModel()
    agent = RepairDefaultAgent(
        model, controller, system_template="system", instance_template="{{task}}",
        step_limit=50, cost_limit=0, wall_time_limit_seconds=0,
    )
    result = agent.run(INSTRUCTION)
    assert result["exit_status"] == "Submitted"
    assert model.calls == 2
    assert controller.state["repair_queries_started"] == 1
    assert controller.state["repair_queries_completed"] == 0
    assert controller.state["repair_actions_executed"] == 0
    assert controller.state["fallback_reason"] == "repair_format_error"
    assert hashlib.sha256(output.read_bytes()).hexdigest() == original_hash
