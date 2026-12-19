"""Run the pinned external loop locally or through the task container's private stdio."""
from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from uuid import uuid4

from dotenv import load_dotenv
from jinja2 import StrictUndefined, Template

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.common import llm
from agent_research.common.config import compose_config, extension_options
from agent_research.common.paths import ROOT
from agent_research.prompts import task_variables
from .manifest import MANIFEST
from .session import Session

ARCHIVE_SHA256 = "f7495519d831df6292121c5d1b9256c60350256e7aef605a379dfb08953004b4"

_SMOKE_NATIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a bash command in the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "description": {"type": "string", "description": "Short summary of the command."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string", "description": "Path to the file to read."}},
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write contents to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file to write."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Edit an existing file by replacing text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file to edit."},
                    "old_string": {"type": "string", "description": "Text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "Find files matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Glob pattern to match."}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Search file contents with a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Regular expression pattern."}},
                "required": ["pattern"],
            },
        },
    },
]


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class CodeBuddyAdapter:
    manifest = MANIFEST

    def __init__(self, config_path=None, *, model_config_path=None, prompt_config_path=None):
        llm.load_project_env(ROOT, load_dotenv)
        self.config, self.config_sources = compose_config(config_path or ROOT / MANIFEST.default_agent_config,
                                                          model_config_path, prompt_config_path)
        if self.config["harness"]["name"] != MANIFEST.name:
            raise ValueError(f"Agent config selects harness {self.config['harness']['name']!r}, not {MANIFEST.name!r}")
        self.container_command = None

    def resolve_model_config(self, model_name=None):
        return llm.resolve_model_config(self.config["model"], model_name)

    def resolve_cost_tracking(self, base_url):
        return llm.resolve_cost_tracking(self.config["model"], base_url)

    def resolve_request_config(self):
        return llm.resolve_request_config(self.config["model"])

    def discover_tools(self, *, smoke: bool = False):
        ssb = extension_options(self.config, "ssb-tools") is not None
        if smoke:
            tools = deepcopy(_SMOKE_NATIVE_TOOLS)
            if ssb:
                from agent_research.tools.spreadsheet import SSB_TOOLS

                tools.extend(deepcopy(SSB_TOOLS))
            return tools
        gepa_opt = extension_options(self.config, "gepa_context") or {}
        tool_cfg = gepa_opt.get("tool_descriptions") if isinstance(gepa_opt, dict) else None
        catalog_path = tool_cfg.get("catalog_path") if isinstance(tool_cfg, dict) else None
        if catalog_path:
            resolved_catalog = Path(catalog_path).expanduser()
            if resolved_catalog.is_file():
                from agent_research.optimizations.gepa_context.tools import catalog_to_openai_tools

                return catalog_to_openai_tools(json.loads(resolved_catalog.read_text()))
        return self._probe_cli_tools(ssb=ssb)

    def _probe_cli_tools(self, *, ssb: bool):
        with tempfile.TemporaryDirectory(prefix="codebuddy-probe-") as probe_dir:
            if self.container_command is not None:
                cmd, cli = self.container_command
                cwd = ROOT
            else:
                cli = os.environ.get("CODEBUDDY_BIN") or shutil.which("codebuddy") or str(
                    ROOT / ".cache/codebuddy-2.109.3/package/bin/codebuddy"
                )
                if not Path(cli).is_file() and not shutil.which(cli):
                    raise FileNotFoundError(
                        f"CodeBuddy CLI not found at {cli}; set CODEBUDDY_BIN or configure "
                        "gepa_context.tool_descriptions.catalog_path"
                    )
                cmd = [sys.executable, str(Path(__file__).with_name("worker.py"))]
                cwd = Path(probe_dir)
            spec = {
                "cli": cli,
                "task": "Inspect available tools.",
                "system": "Tool discovery probe.",
                "steps": 1,
                "input": 32768,
                "output": 1024,
                "wall": 30,
                "command_timeout": 10,
            }
            raw_tools = None
            stderr_tail = deque(maxlen=64)
            with subprocess.Popen(
                cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
            ) as proc:
                def drain_stderr():
                    if proc.stderr is None:
                        return
                    for err_line in proc.stderr:
                        stderr_tail.append(err_line)

                stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
                stderr_thread.start()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(json.dumps(spec) + "\n")
                    proc.stdin.flush()
                    for line in proc.stdout:
                        frame = json.loads(line)
                        kind = frame.get("kind")
                        if kind == "request":
                            raw_tools = frame["value"]["request"].get("tools")
                            proc.stdin.write(json.dumps({"stop": True}) + "\n")
                            proc.stdin.flush()
                            break
                        if kind == "done":
                            break
                finally:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                proc.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                    stderr_thread.join(timeout=1)
            if not isinstance(raw_tools, list) or not raw_tools:
                tail = "".join(stderr_tail)[-2048:].strip()
                detail = f": {tail}" if tail else ""
                raise RuntimeError(f"CodeBuddy tool discovery probe did not capture any tools{detail}")
            if ssb:
                from agent_research.tools.spreadsheet import SSB_TOOLS

                raw_tools = [*raw_tools, *deepcopy(SSB_TOOLS)]
            return raw_tools

    async def setup_harbor(self, environment):
        if not hasattr(environment, "_run_docker_compose_command"):
            raise RuntimeError("CodeBuddy Harbor setup requires a Docker Compose environment")
        # Harbor 0.25.0 owns the container. Resolve this trial's main service only.
        result = await environment._run_docker_compose_command(["ps", "-q", "main"])
        container = result.stdout.strip()
        if not re.fullmatch(r"[a-f0-9]{12,64}", container):
            raise RuntimeError("Cannot resolve CodeBuddy trial container")
        target = "/tmp/codebuddy-" + uuid4().hex
        result = await environment.exec(f"mkdir -m 700 {target} && uname -m")
        if result.return_code:
            raise RuntimeError("Cannot prepare CodeBuddy trial runtime")
        raw_arch = result.stdout.strip()
        machine = raw_arch.splitlines()[-1].strip() if raw_arch else ""
        arch = {"aarch64": "arm64", "x86_64": "x64"}.get(machine)
        if arch is None:
            raise RuntimeError(f"Unsupported CodeBuddy container architecture: {raw_arch!r}")
        cache = ROOT / ".cache/codebuddy-2.109.3"
        if "CODEBUDDY_ARCHIVE" in os.environ:
            archive = Path(os.environ["CODEBUDDY_ARCHIVE"])
            if not archive.is_file():
                raise FileNotFoundError(f"CodeBuddy runtime archive not found at {archive} (CODEBUDDY_ARCHIVE)")
        else:
            primary = cache / "codebuddy.tgz"
            fallback = ROOT / ".cache/codebuddy-code-2.109.3.tgz"
            archive = primary if primary.is_file() else fallback
            if not archive.is_file():
                raise FileNotFoundError(
                    f"CodeBuddy runtime archive not found at {primary} or {fallback}; set CODEBUDDY_ARCHIVE"
                )
        if _file_sha256(archive) != ARCHIVE_SHA256:
            raise ValueError("CodeBuddy runtime archive digest mismatch")
        node = Path(os.environ.get("CODEBUDDY_LINUX_NODE", cache / f"node-v22.16.0-linux-{arch}/bin/node"))
        if not node.is_file():
            raise FileNotFoundError(f"CodeBuddy Node binary not found at {node}; set CODEBUDDY_LINUX_NODE")
        expected_node_sha = os.environ.get("CODEBUDDY_NODE_SHA256")
        if expected_node_sha and _file_sha256(node) != expected_node_sha:
            raise ValueError("CodeBuddy Node binary digest mismatch")
        await environment.upload_file(node, target + "/node")
        await environment.upload_file(archive, target + "/cli.tgz")
        await environment.upload_file(Path(__file__).with_name("worker.py"), target + "/worker.py")
        result = await environment.exec(f"chmod 755 {target}/node && tar -xzf {target}/cli.tgz -C {target}")
        if result.return_code:
            raise RuntimeError("Cannot install pinned CodeBuddy in this trial")
        cmd = ["docker", "exec", "-i", "-w", "/workspace", container, "sh", "-c",
               f'export PATH={shlex.quote(target)}:"$PATH"; exec python3 {target}/worker.py']
        self.container_command = cmd, target + "/package/bin/codebuddy"

    def run(self, task, *, workdir, output, smoke=False, model_name=None, executor=None, step_limit=None):
        options = self.config["agent"]
        steps = options.get("step_limit", 0) if step_limit is None else step_limit
        model = self.resolve_model_config(model_name) if not smoke else {
            "name": "openai/harness-smoke", "api_key": None, "base_url": None}
        session = Session(self, task, model, smoke, steps)
        variables = {"task": task, "instruction": task, "cwd": str(workdir), **task_variables(session.prompts, task)}
        def render(field):
            return Template(session.prompts[field], undefined=StrictUndefined).render(**variables)
        if executor is None:
            cli = os.environ.get("CODEBUDDY_BIN") or shutil.which("codebuddy") or str(
                ROOT / ".cache/codebuddy-2.109.3/package/bin/codebuddy")
            cmd = [sys.executable, str(Path(__file__).with_name("worker.py"))]
            cwd = workdir
        else:
            if not self.container_command:
                raise RuntimeError("CodeBuddy requires Docker trial setup")
            cmd, cli = self.container_command
            cwd = ROOT
        spec = {"cli": cli, "task": render("instance_template"), "system": render("system_template"),
                "steps": steps, "input": session.input, "output": session.output,
                "wall": options.get("wall_time_limit_seconds", 0),
                "command_timeout": options.get("command_timeout_seconds", 120)}
        if extension_options(self.config, "ssb-tools") is not None:
            from agent_research.tools.spreadsheet import RESOURCE_ROOT
            spec["viewer"] = (RESOURCE_ROOT / "view_xlsx.py").read_text()
        output.parent.mkdir(parents=True, exist_ok=True)
        failure = None
        done = False
        stdin_closed = False
        try:
            with output.with_suffix(".events.jsonl").open("w") as events, subprocess.Popen(
                cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
            ) as proc:
                stderr_tail = deque(maxlen=64)
                def drain_stderr():
                    if proc.stderr is None:
                        return
                    for err_line in proc.stderr:
                        stderr_tail.append(err_line)
                stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
                stderr_thread.start()
                try:
                    proc.stdin.write(json.dumps(spec) + "\n")
                    proc.stdin.flush()
                    for line in proc.stdout:
                        frame = json.loads(line)
                        kind, value = frame["kind"], frame["value"]
                        if kind == "event":
                            events.write(json.dumps(value, ensure_ascii=False) + "\n")
                            events.flush()
                            session.event(value)
                        elif kind == "request":
                            try:
                                reply = session.request(value)
                            except StopDecision as stop:
                                session.status = stop.status.value
                                reply = {"stop": True}
                            except Exception as exc:
                                failure = exc
                                reply = {"stop": True}
                            try:
                                proc.stdin.write(json.dumps(reply) + "\n")
                                proc.stdin.flush()
                            except (BrokenPipeError, OSError):
                                # The CLI/worker closed its input while this request was pending
                                # (for example the CLI's own request timeout fired). Keep the
                                # partial trajectory and end as a graded time-out if the session
                                # had not already chosen a status.
                                if failure is None and session.status is None:
                                    session.status = ExitStatus.TIME_EXCEEDED.value
                                stdin_closed = True
                                break
                        elif kind == "done":
                            done = True
                            if failure is None:
                                session.finish(value)
                    if failure:
                        raise failure
                    rc = proc.wait()
                    stderr_thread.join(timeout=1)
                    incomplete_timeout = stdin_closed and session.status == ExitStatus.TIME_EXCEEDED.value
                    if (rc or not done) and not incomplete_timeout:
                        tail = "".join(stderr_tail)[-4096:].strip()
                        detail = f": {tail}" if tail else ""
                        raise RuntimeError(f"CodeBuddy worker exited without a complete exchange (code={rc}){detail}")
                finally:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                proc.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                    stderr_thread.join(timeout=1)
        finally:
            data = session.trajectory()
            data["info"]["config_sources"] = self.config_sources
            output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        return {"exit_status": session.status, "submission": (session.result or {}).get("result", "")}, data
