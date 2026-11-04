"""Host-local command executor for harness-neutral loops (no submission semantics).

Real benchmarks use the Harbor executor; this runs model commands on the host.
"""
import os
import platform
import signal
import subprocess
from types import SimpleNamespace


class LocalExecutor:
    def __init__(self, *, cwd="", timeout=30, env=None):
        self.config = SimpleNamespace(cwd=str(cwd), timeout=timeout, env=dict(env or {}))

    def execute(self, action, cwd="", *, timeout=None):
        command = action.get("command", "")
        try:
            result = _run(command, cwd or self.config.cwd or os.getcwd(), os.environ | self.config.env,
                          timeout or self.config.timeout)
            return {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as error:
            raw = getattr(error, "output", None)
            raw = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
            return {"output": raw, "returncode": -1,
                    "exception_info": f"An error occurred while executing the command: {error}",
                    "extra": {"exception_type": type(error).__name__, "exception": str(error)}}

    def get_template_vars(self, **kwargs):
        return {"cwd": self.config.cwd, "timeout": self.config.timeout, **platform.uname()._asdict(), **kwargs}

    def serialize(self):
        return {"info": {"config": {"environment": {"cwd": self.config.cwd, "timeout": self.config.timeout},
                                    "environment_type": f"{type(self).__module__}.{type(self).__name__}"}}}


def _run(command, cwd, env, timeout):
    """Kill the whole process group on timeout so no children are orphaned."""
    process = subprocess.Popen(command, shell=True, text=True, cwd=cwd, env=env, encoding="utf-8",
                               errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=os.name == "posix")
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
        stdout, _ = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout)
    return subprocess.CompletedProcess(command, process.returncode, stdout=stdout)
