"""SWE-ReX deployment and persistent Bash runtime backed by a neutral Executor."""
from __future__ import annotations

import base64
import fcntl
import io
import json
import logging
import os
import pty
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import termios
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from swerex.deployment.abstract import AbstractDeployment
from swerex.deployment.hooks.abstract import CombinedDeploymentHook, DeploymentHook
from swerex.exceptions import (
    CommandTimeoutError,
    DeploymentNotStartedError,
    DeploymentStartupError,
    NonZeroExitCodeError,
    SessionDoesNotExistError,
    SessionExistsError,
    SessionNotInitializedError,
)
from swerex.runtime.abstract import (
    AbstractRuntime,
    Action,
    BashAction,
    BashInterruptAction,
    BashObservation,
    CloseBashSessionResponse,
    CloseResponse,
    CloseSessionRequest,
    CloseSessionResponse,
    Command,
    CommandResponse,
    CreateBashSessionRequest,
    CreateBashSessionResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    IsAliveResponse,
    Observation,
    ReadFileRequest,
    ReadFileResponse,
    UploadRequest,
    UploadResponse,
    WriteFileRequest,
    WriteFileResponse,
)

from agent_research.agents.base import Executor, StopDecision
from agent_research.common.execution import DEFAULT_TIMEOUT_TEMPLATE, ExecutionEnvironment
from agent_research.common.executors import LocalExecutor

__all__ = ["ExecutorDeployment", "PersistentBashRuntime"]

_SUBMISSION_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_SWE_SUBMISSION_MARKER = "<<SWE_AGENT_SUBMISSION>>"
_ROOT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_./-])(/root)(?=$|/|\s|[\"'`:;,)=&|<>])")
_UPLOAD_CHUNK_BYTES = 24_000


def _map_root_path(path: str, virtual_root: str | None) -> str:
    """Redirect /root and /root/... to virtual_root when /root is not writable."""
    if virtual_root is None:
        return path
    if path == "/root":
        return virtual_root
    if path.startswith("/root/"):
        return virtual_root + path[5:]
    return path


def _rewrite_root_command(command: str, virtual_root: str | None) -> str:
    """Rewrite /root path tokens inside shell commands when virtual_root is active."""
    if virtual_root is None or "/root" not in command:
        return command
    return _ROOT_TOKEN_RE.sub(lambda _match: virtual_root, command)


def _translate_plain_submission(output: str, returncode: int | None, timed_out: bool) -> str:
    """Bridge mini/micro plain-bash submission protocol to SWE-agent's marker."""
    if timed_out or returncode != 0:
        return output
    lines = output.lstrip().splitlines(keepends=True)
    if not lines or lines[0].strip() != _SUBMISSION_MARKER:
        return output
    payload = "".join(lines[1:])
    return f"{_SWE_SUBMISSION_MARKER}\n{payload}" if payload else f"{_SWE_SUBMISSION_MARKER}\n"


def _drain_fd(fd: int, duration: float = 0.05) -> bytes:
    """Drain currently buffered bytes from a non-blocking/selectable fd."""
    chunks: list[bytes] = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], max(0.0, min(0.02, deadline - time.monotonic())))
        if not ready:
            break
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _spawn_pty_bash(workdir: str | None, env: dict[str, str]) -> tuple[subprocess.Popen[bytes], int]:
    """Spawn /bin/bash --norc --noprofile attached to a clean non-echoing PTY."""
    master, slave = pty.openpty()
    try:
        attrs = termios.tcgetattr(slave)
        attrs[3] &= ~termios.ECHO
        attrs[1] &= ~termios.OPOST
        termios.tcsetattr(slave, termios.TCSANOW, attrs)

        def _setup_tty() -> None:
            os.setsid()
            fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

        bash_env = dict(env)
        bash_env["BASH_SILENCE_DEPRECATION_WARNING"] = "1"
        bash_env["PS1"] = ""
        bash_env["PS2"] = ""
        bash_env["PS0"] = ""
        proc = subprocess.Popen(
            ["/bin/bash", "--norc", "--noprofile"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            cwd=workdir if workdir and os.path.isdir(workdir) else None,
            env=bash_env,
            preexec_fn=_setup_tty,
            close_fds=True,
        )
    finally:
        os.close(slave)
    return proc, master


class _LocalBashSession:
    """In-process persistent bash session on the host via PTY + sentinel protocol."""

    def __init__(
        self,
        *,
        session_dir: Path,
        workdir: str | None,
        env: dict[str, str],
        virtual_root: str | None,
    ) -> None:
        self.session_dir = session_dir
        self.workdir = workdir
        self.env = dict(env)
        self.virtual_root = virtual_root
        self._proc: subprocess.Popen[bytes] | None = None
        self._master: int | None = None
        self._lock = threading.Lock()
        self._seq = 0

    def start(self, startup_source: list[str], startup_timeout: float) -> str:
        if self.virtual_root is not None:
            self.env["ROOT"] = self.virtual_root
        self._proc, self._master = _spawn_pty_bash(self.workdir, self.env)
        init_cmds = [
            "set -m",
            "export PS1='' PS2='' PS0=''",
            'export _SWE_WORKDIR="$(pwd -P)"',
            'exit() { return "${1:-0}"; }',
        ]
        if self.virtual_root is not None:
            init_cmds.append(f"export ROOT={shlex.quote(self.virtual_root)}")
        for source in startup_source:
            mapped = _map_root_path(source, self.virtual_root)
            quoted = shlex.quote(mapped)
            init_cmds.append(f"[ -f {quoted} ] && . {quoted} < /dev/null")
        init_cmds.append("export PS1='' PS2='' PS0=''")
        output, _, timed_out = self._run_raw("\n".join(init_cmds), timeout=max(5.0, float(startup_timeout)))
        if timed_out:
            raise DeploymentStartupError("Timed out initializing local persistent bash session")
        return output

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._master is not None

    def _interrupt_locked(self) -> str:
        assert self._proc is not None and self._master is not None
        recovered_bytes = b""
        try:
            fg = os.tcgetpgrp(self._master)
        except OSError:
            fg = -1
        if fg > 0 and fg != self._proc.pid:
            try:
                os.killpg(fg, signal.SIGKILL)
            except OSError:
                pass
            recovered_bytes += _drain_fd(self._master, 0.15)
        try:
            os.write(self._master, b"\x03")
        except OSError:
            pass
        recovered_bytes += _drain_fd(self._master, 0.1)
        marker = f"__SWE_REC_{uuid.uuid4().hex}__"
        try:
            os.write(self._master, f"\nprintf '\\n{marker}\\n'\n".encode("utf-8"))
        except OSError:
            return recovered_bytes.decode("utf-8", errors="replace")
        deadline = time.monotonic() + 2.0
        buf = b""
        token = f"{marker}".encode("utf-8")
        while time.monotonic() < deadline:
            ready, _, _ = select.select([self._master], [], [], max(0.01, deadline - time.monotonic()))
            if not ready:
                continue
            try:
                chunk = os.read(self._master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            if token in buf:
                break
        return recovered_bytes.decode("utf-8", errors="replace")

    def _run_raw(self, command: str, timeout: float | None) -> tuple[str, int, bool]:
        with self._lock:
            if not self.is_alive():
                raise SessionNotInitializedError("Persistent bash session is not running")
            assert self._proc is not None and self._master is not None
            self._seq += 1
            cmd_path = self.session_dir / f"cmd_{self._seq}_{uuid.uuid4().hex[:8]}.sh"
            cmd_path.write_text(command.rstrip("\n") + "\n", encoding="utf-8")
            sentinel = f"__SWE_DONE_{uuid.uuid4().hex}__"
            pattern = re.compile(rb"(?:^|\n)" + re.escape(sentinel.encode("utf-8")) + rb":(-?\d+)\r?\n")
            _drain_fd(self._master, 0.005)
            payload = (
                f": ; . {shlex.quote(str(cmd_path))} < /dev/null\n"
                "__swe_ec=$?\n"
                f"printf '\\n{sentinel}:%d\\n' \"$__swe_ec\"\n"
            )
            os.write(self._master, payload.encode("utf-8"))

            buf = b""
            deadline = None if timeout is None else (time.monotonic() + max(0.001, float(timeout)))
            try:
                while True:
                    wait_sec = 0.25 if deadline is None else max(0.0, deadline - time.monotonic())
                    if deadline is not None and wait_sec <= 0.0:
                        partial = buf.decode("utf-8", errors="replace")
                        self._recover_after_timeout_locked(sentinel, pattern)
                        return partial, -1, True
                    ready, _, _ = select.select([self._master], [], [], min(wait_sec, 0.25))
                    if not ready:
                        if self._proc.poll() is not None:
                            break
                        continue
                    try:
                        chunk = os.read(self._master, 65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    match = pattern.search(buf)
                    if match is not None:
                        output = buf[: match.start()].decode("utf-8", errors="replace")
                        exit_code = int(match.group(1))
                        return output, exit_code, False

                # Shell exited before sentinel arrived.
                output = buf.decode("utf-8", errors="replace")
                rc = self._proc.poll()
                return output, (-1 if rc is None else rc), False
            finally:
                try:
                    cmd_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _recover_after_timeout_locked(self, sentinel: str, pattern: re.Pattern[bytes]) -> None:
        assert self._proc is not None and self._master is not None
        try:
            fg = os.tcgetpgrp(self._master)
        except OSError:
            fg = -1
        if fg > 0 and fg != self._proc.pid:
            try:
                os.killpg(fg, signal.SIGKILL)
            except OSError:
                pass
            drain = b""
            drain_deadline = time.monotonic() + 1.5
            while time.monotonic() < drain_deadline:
                ready, _, _ = select.select([self._master], [], [], max(0.01, drain_deadline - time.monotonic()))
                if not ready:
                    continue
                try:
                    chunk = os.read(self._master, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                drain += chunk
                if pattern.search(drain) is not None:
                    return
        self._interrupt_locked()

    def run(self, command: str, timeout: float | None) -> tuple[str, int, bool]:
        return self._run_raw(command, timeout)

    def interrupt(self) -> str:
        with self._lock:
            if not self.is_alive():
                return ""
            return self._interrupt_locked()

    def close(self) -> None:
        with self._lock:
            master, self._master = self._master, None
            proc, self._proc = self._proc, None
            if master is not None:
                try:
                    os.write(master, b"unset -f exit 2>/dev/null; builtin exit 0\n")
                except OSError:
                    pass
                try:
                    os.close(master)
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass


_REMOTE_DAEMON_SCRIPT = r'''import base64
import fcntl
import json
import os
import pty
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import termios
import time
import uuid

SESSION_DIR = sys.argv[1]
SOCK_PATH = os.path.join(SESSION_DIR, "sock")
READY_PATH = os.path.join(SESSION_DIR, "ready")
VIRTUAL_ROOT = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
STARTUP_SOURCES = json.loads(base64.b64decode(sys.argv[3]).decode("utf-8")) if len(sys.argv) > 3 and sys.argv[3] else []

def drain_fd(fd, duration=0.02):
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        r, _, _ = select.select([fd], [], [], max(0.0, min(0.01, deadline - time.monotonic())))
        if not r:
            break
        try:
            if not os.read(fd, 65536):
                break
        except OSError:
            break

master, slave = pty.openpty()
attrs = termios.tcgetattr(slave)
attrs[3] &= ~termios.ECHO
attrs[1] &= ~termios.OPOST
termios.tcsetattr(slave, termios.TCSANOW, attrs)

def setup_tty():
    os.setsid()
    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

bash_env = dict(os.environ)
bash_env["BASH_SILENCE_DEPRECATION_WARNING"] = "1"
bash_env["PS1"] = ""
bash_env["PS2"] = ""
bash_env["PS0"] = ""
if VIRTUAL_ROOT:
    bash_env["ROOT"] = VIRTUAL_ROOT

bash_proc = subprocess.Popen(
    ["/bin/bash", "--norc", "--noprofile"],
    stdin=slave,
    stdout=slave,
    stderr=slave,
    env=bash_env,
    preexec_fn=setup_tty,
    close_fds=True,
)
os.close(slave)

seq = 0

def recover(sentinel, pattern):
    try:
        fg = os.tcgetpgrp(master)
    except OSError:
        fg = -1
    if fg > 0 and fg != bash_proc.pid:
        try:
            os.killpg(fg, signal.SIGKILL)
        except OSError:
            pass
        buf = b""
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            r, _, _ = select.select([master], [], [], max(0.01, end - time.monotonic()))
            if not r:
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            if pattern.search(buf) is not None:
                return
    interrupt_bash()

def interrupt_bash():
    try:
        fg = os.tcgetpgrp(master)
    except OSError:
        fg = -1
    if fg > 0 and fg != bash_proc.pid:
        try:
            os.killpg(fg, signal.SIGKILL)
        except OSError:
            pass
        drain_fd(master, 0.15)
    try:
        os.write(master, b"\x03")
    except OSError:
        pass
    drain_fd(master, 0.1)
    marker = "__SWE_REC_%s__" % uuid.uuid4().hex
    try:
        os.write(master, ("\nprintf '\\n%s\\n'\n" % marker).encode("utf-8"))
    except OSError:
        return
    end = time.monotonic() + 2.0
    buf = b""
    tok = marker.encode("utf-8")
    while time.monotonic() < end:
        r, _, _ = select.select([master], [], [], max(0.01, end - time.monotonic()))
        if not r:
            continue
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        if tok in buf:
            break

def run_cmd(command, timeout):
    global seq
    if bash_proc.poll() is not None:
        return {"ok": False, "error": "Bash session exited", "output": "", "exit_code": bash_proc.returncode, "timed_out": False}
    seq += 1
    cmd_path = os.path.join(SESSION_DIR, "cmd_%d_%s.sh" % (seq, uuid.uuid4().hex[:8]))
    with open(cmd_path, "w", encoding="utf-8") as f:
        f.write(command.rstrip("\n") + "\n")
    sentinel = "__SWE_DONE_%s__" % uuid.uuid4().hex
    pattern = re.compile(rb"(?:^|\n)" + re.escape(sentinel.encode("utf-8")) + rb":(-?\d+)\r?\n")
    drain_fd(master, 0.005)
    payload = ": ; . %s < /dev/null\n__swe_ec=$?\nprintf '\\n%s:%%d\\n' \"$__swe_ec\"\n" % (shlex.quote(cmd_path), sentinel)
    os.write(master, payload.encode("utf-8"))
    buf = b""
    deadline = None if timeout is None else (time.monotonic() + max(0.001, float(timeout)))
    try:
        while True:
            wait_sec = 0.25 if deadline is None else max(0.0, deadline - time.monotonic())
            if deadline is not None and wait_sec <= 0.0:
                partial = buf.decode("utf-8", errors="replace")
                recover(sentinel, pattern)
                return {"ok": True, "output": partial, "exit_code": -1, "timed_out": True}
            r, _, _ = select.select([master], [], [], min(wait_sec, 0.25))
            if not r:
                if bash_proc.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            m = pattern.search(buf)
            if m is not None:
                return {"ok": True, "output": buf[:m.start()].decode("utf-8", errors="replace"), "exit_code": int(m.group(1)), "timed_out": False}
        rc = bash_proc.poll()
        return {"ok": True, "output": buf.decode("utf-8", errors="replace"), "exit_code": -1 if rc is None else rc, "timed_out": False}
    finally:
        try:
            os.unlink(cmd_path)
        except OSError:
            pass

init_cmds = [
    "set -m",
    "export PS1='' PS2='' PS0=''",
    'export _SWE_WORKDIR="$(pwd -P)"',
    'exit() { return "${1:-0}"; }',
]
if VIRTUAL_ROOT:
    init_cmds.append("export ROOT=" + shlex.quote(VIRTUAL_ROOT))
for src in STARTUP_SOURCES:
    q = shlex.quote(src)
    init_cmds.append("[ -f %s ] && . %s < /dev/null" % (q, q))
init_cmds.append("export PS1='' PS2='' PS0=''")
init_res = run_cmd("\n".join(init_cmds), 10.0)

if os.path.exists(SOCK_PATH):
    os.unlink(SOCK_PATH)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(SOCK_PATH)
srv.listen(8)
with open(READY_PATH, "w", encoding="utf-8") as f:
    f.write(init_res.get("output", ""))

try:
    while True:
        rlist, _, _ = select.select([srv], [], [], 0.02)
        if rlist:
            conn, _ = srv.accept()
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                op = req.get("op")
                if op == "ping":
                    resp = {"ok": True, "alive": bash_proc.poll() is None}
                elif op == "exec":
                    resp = run_cmd(req["command"], req.get("timeout"))
                elif op == "interrupt":
                    interrupt_bash()
                    resp = {"ok": True, "output": "", "exit_code": 0}
                elif op == "shutdown":
                    conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                    break
                else:
                    resp = {"ok": False, "error": "Unknown op"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        # Also serve atomic file-IPC requests (fallback when AF_UNIX connect is sandbox-blocked).
        should_stop = False
        for name in sorted(os.listdir(SESSION_DIR)):
            if not (name.startswith("rpc_req_") and name.endswith(".json")):
                continue
            req_path = os.path.join(SESSION_DIR, name)
            rid = name[len("rpc_req_"):-len(".json")]
            resp_path = os.path.join(SESSION_DIR, "rpc_resp_%s.json" % rid)
            resp_tmp = os.path.join(SESSION_DIR, ".rpc_resp_%s.tmp" % rid)
            try:
                with open(req_path, "r", encoding="utf-8") as rf:
                    req = json.load(rf)
                os.unlink(req_path)
            except OSError:
                continue
            op = req.get("op")
            if op == "ping":
                resp = {"ok": True, "alive": bash_proc.poll() is None}
            elif op == "exec":
                resp = run_cmd(req["command"], req.get("timeout"))
            elif op == "interrupt":
                interrupt_bash()
                resp = {"ok": True, "output": "", "exit_code": 0}
            elif op == "shutdown":
                resp = {"ok": True}
                should_stop = True
            else:
                resp = {"ok": False, "error": "Unknown op"}
            with open(resp_tmp, "w", encoding="utf-8") as wf:
                wf.write(json.dumps(resp))
            os.replace(resp_tmp, resp_path)
            if should_stop:
                break
        if should_stop:
            break
finally:
    srv.close()
    try:
        os.write(master, b"unset -f exit 2>/dev/null; builtin exit 0\n")
    except OSError:
        pass
    try:
        os.close(master)
    except OSError:
        pass
    if bash_proc.poll() is None:
        try:
            bash_proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(bash_proc.pid, signal.SIGKILL)
            except OSError:
                bash_proc.kill()
    shutil.rmtree(SESSION_DIR, ignore_errors=True)
'''

_REMOTE_CLIENT_SCRIPT = r'''import base64
import json
import os
import socket
import sys
import time
import uuid

sock_path = sys.argv[1]
raw = sys.stdin.read().strip()
payload = base64.b64decode(raw)
if not payload.endswith(b"\n"):
    payload += b"\n"
cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    cli.connect(sock_path)
    cli.sendall(payload)
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = cli.recv(65536)
        if not chunk:
            break
        buf += chunk
    cli.close()
    sys.stdout.write(buf.decode("utf-8", errors="replace"))
except PermissionError:
    cli.close()
    session_dir = os.path.dirname(sock_path)
    rid = uuid.uuid4().hex
    req_tmp = os.path.join(session_dir, ".rpc_req_%s.tmp" % rid)
    req_path = os.path.join(session_dir, "rpc_req_%s.json" % rid)
    resp_path = os.path.join(session_dir, "rpc_resp_%s.json" % rid)
    with open(req_tmp, "wb") as f:
        f.write(payload)
    os.replace(req_tmp, req_path)
    while not os.path.exists(resp_path):
        time.sleep(0.01)
    with open(resp_path, "r", encoding="utf-8", errors="replace") as f:
        out = f.read()
    try:
        os.unlink(resp_path)
    except OSError:
        pass
    sys.stdout.write(out)
'''


class _HarborBashSession:
    """Persistent bash session running inside a Harbor container via Unix-socket daemon."""

    def __init__(self, executor: Executor, *, session_dir: str, virtual_root: str | None) -> None:
        self._executor = executor
        self.session_dir = session_dir
        self.virtual_root = virtual_root
        self._sock_path = f"{session_dir}/sock"
        self._daemon_path = f"{session_dir}/daemon.py"
        self._client_path = f"{session_dir}/client.py"
        self._ready_path = f"{session_dir}/ready"
        self._started = False

    def start(self, startup_source: list[str], startup_timeout: float) -> str:
        mapped_sources = [_map_root_path(s, self.virtual_root) for s in startup_source]
        daemon_b64 = base64.b64encode(_REMOTE_DAEMON_SCRIPT.encode("utf-8")).decode("ascii")
        client_b64 = base64.b64encode(_REMOTE_CLIENT_SCRIPT.encode("utf-8")).decode("ascii")
        sources_b64 = base64.b64encode(json.dumps(mapped_sources).encode("utf-8")).decode("ascii")
        wait_limit = max(5.0, float(startup_timeout))
        launcher = (
            "import base64, os, subprocess, sys, time\n"
            f"os.makedirs({self.session_dir!r}, exist_ok=True)\n"
            f"open({self._daemon_path!r}, 'wb').write(base64.b64decode({daemon_b64!r}))\n"
            f"open({self._client_path!r}, 'wb').write(base64.b64decode({client_b64!r}))\n"
            f"args = [sys.executable, {self._daemon_path!r}, {self.session_dir!r}, {self.virtual_root or ''!r}, {sources_b64!r}]\n"
            "proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)\n"
            f"deadline = time.monotonic() + {wait_limit!r}\n"
            f"ready = {self._ready_path!r}\n"
            "while time.monotonic() < deadline:\n"
            "    if os.path.exists(ready):\n"
            "        out = open(ready, 'r', encoding='utf-8', errors='replace').read()\n"
            "        print(out, end='')\n"
            "        sys.exit(0)\n"
            "    if proc.poll() is not None:\n"
            "        sys.stderr.write('daemon exited early: %r\\n' % proc.returncode)\n"
            "        sys.exit(1)\n"
            "    time.sleep(0.02)\n"
            "sys.stderr.write('daemon startup timed out\\n')\n"
            "sys.exit(1)\n"
        )
        res = self._executor.execute(
            {"command": shlex.join(["python3", "-c", launcher])},
            timeout=max(15, int(wait_limit) + 5),
        )
        if res.get("returncode") != 0:
            raise DeploymentStartupError(f"Failed to start Harbor bash session daemon: {res.get('output', '')}")
        self._started = True
        return res.get("output", "")

    def _rpc(self, request: dict[str, Any], *, exec_timeout: float | None = None) -> dict[str, Any]:
        req_b64 = base64.b64encode(json.dumps(request).encode("utf-8")).decode("ascii")
        cmd = (
            f"python3 {shlex.quote(self._client_path)} {shlex.quote(self._sock_path)} << '__SWE_EOF__'\n"
            f"{req_b64}\n"
            "__SWE_EOF__"
        )
        res = self._executor.execute({"command": cmd}, timeout=exec_timeout)
        if res.get("returncode") != 0:
            raise SessionNotInitializedError(f"Harbor session RPC failed: {res.get('output', '')}")
        text = (res.get("output") or "").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise SessionNotInitializedError(f"Invalid daemon response: {text!r}") from error

    def is_alive(self) -> bool:
        if not self._started:
            return False
        try:
            resp = self._rpc({"op": "ping"}, exec_timeout=5)
            return bool(resp.get("ok") and resp.get("alive"))
        except Exception:
            return False

    def run(self, command: str, timeout: float | None) -> tuple[str, int, bool]:
        if not self._started:
            raise SessionNotInitializedError("Harbor bash session not started")
        effective_timeout = float(self._executor.config.timeout if timeout is None else timeout)
        resp = self._rpc(
            {"op": "exec", "command": command, "timeout": effective_timeout},
            exec_timeout=max(10.0, effective_timeout + 5.0),
        )
        if not resp.get("ok"):
            raise SessionNotInitializedError(resp.get("error", "Harbor bash session error"))
        return resp.get("output", ""), int(resp.get("exit_code", -1)), bool(resp.get("timed_out", False))

    def interrupt(self) -> str:
        if not self._started:
            return ""
        resp = self._rpc({"op": "interrupt"}, exec_timeout=10)
        return resp.get("output", "")

    def close(self) -> None:
        was_started = self._started
        self._started = False
        if not was_started:
            return
        try:
            self._rpc({"op": "shutdown"}, exec_timeout=5)
        except Exception:
            try:
                self._executor.execute({"command": f"rm -rf {shlex.quote(self.session_dir)}"}, timeout=5)
            except Exception:
                pass


class _SessionBridgeExecutor:
    """Executor presented to ExecutionEnvironment so session runs and archiving share one interface."""

    def __init__(self, runtime: PersistentBashRuntime, executor: Executor) -> None:
        self._runtime = runtime
        self._executor = executor
        self.config = executor.config

    def execute(self, action: dict[str, Any], cwd: str = "", *, timeout: int | float | None = None) -> dict[str, Any]:
        if action.get("_in_session"):
            session_name = action.get("_session", "default")
            return self._runtime._run_session_action(session_name, action["command"], timeout=timeout)
        return self._executor.execute(action, cwd=cwd, timeout=timeout)

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return self._executor.get_template_vars(**kwargs)

    def serialize(self) -> dict[str, Any]:
        return self._executor.serialize()


class PersistentBashRuntime(AbstractRuntime):
    """SWE-ReX AbstractRuntime bridging persistent bash sessions over a neutral Executor."""

    def __init__(
        self,
        executor: Executor,
        *,
        workdir: str | Path | None = None,
        timeout_template: str = DEFAULT_TIMEOUT_TEMPLATE,
        archive_observations: bool = False,
        plain_submission_marker: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self._executor = executor
        self._is_local = isinstance(executor, LocalExecutor)
        cfg_cwd = getattr(getattr(executor, "config", None), "cwd", "")
        self._workdir = str(workdir) if workdir is not None else (str(cfg_cwd) if cfg_cwd else os.getcwd())
        self.plain_submission_marker = bool(plain_submission_marker)
        self.logger = logger or logging.getLogger(__name__)
        self._sessions: dict[str, _LocalBashSession | _HarborBashSession] = {}
        self._local_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.session_dir: str = ""
        self.virtual_root: str | None = None
        self._initialized = False
        self._closed = False
        self.last_stop_decision: StopDecision | None = None
        self.last_execution_result: dict[str, Any] | None = None
        self._bridge_executor = _SessionBridgeExecutor(self, executor)
        self.execution_env = ExecutionEnvironment(
            self._bridge_executor,
            timeout_template=timeout_template,
            archive_observations=archive_observations,
        )

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        if self._is_local:
            self._local_temp_dir = tempfile.TemporaryDirectory(prefix="swe-session-")
            self.session_dir = self._local_temp_dir.name
            self.virtual_root = self._probe_local_root()
        else:
            self.session_dir = f"/tmp/swe-session-{uuid.uuid4().hex[:12]}"
            self.virtual_root = self._probe_remote_root()
        self._initialized = True

    def _probe_local_root(self) -> str | None:
        probe_dir = Path("/root")
        try:
            probe_dir.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".swe_probe_", dir=str(probe_dir))
            os.close(fd)
            os.unlink(name)
            return None
        except OSError:
            vroot = Path(self.session_dir) / "root"
            vroot.mkdir(parents=True, exist_ok=True)
            return str(vroot)

    def _probe_remote_root(self) -> str | None:
        vroot = f"{self.session_dir}/root"
        probe_name = f".swe_probe_{uuid.uuid4().hex[:8]}"
        script = (
            "import os, pathlib, sys\n"
            f"pathlib.Path({self.session_dir!r}).mkdir(parents=True, exist_ok=True)\n"
            "root = pathlib.Path('/root')\n"
            "try:\n"
            "    root.mkdir(parents=True, exist_ok=True)\n"
            f"    p = root / {probe_name!r}\n"
            "    p.write_text('ok')\n"
            "    p.unlink()\n"
            "    print('WRITABLE')\n"
            "except OSError:\n"
            f"    pathlib.Path({vroot!r}).mkdir(parents=True, exist_ok=True)\n"
            "    print('VIRTUAL')\n"
        )
        res = self._executor.execute({"command": shlex.join(["python3", "-c", script])}, timeout=10)
        if res.get("returncode") != 0:
            raise DeploymentStartupError(f"Failed probing /root writability: {res.get('output', '')}")
        return None if res.get("output", "").strip().splitlines()[-1:] == ["WRITABLE"] else vroot

    def reset_execution_metrics(self) -> None:
        """Clear ExecutionEnvironment counters after setup so metrics reflect agent tool calls only."""
        self.execution_env.consecutive_timeouts = 0
        self.execution_env.events.clear()
        self.execution_env.tool_calls.clear()
        self.execution_env.tool_seconds = 0.0
        self.execution_env.started = time.monotonic()
        self.last_stop_decision = None
        self.last_execution_result = None

    def serialize(self) -> dict[str, Any]:
        return self.execution_env.serialize()

    def _run_session_action(
        self,
        session_name: str,
        command: str,
        *,
        timeout: int | float | None = None,
    ) -> dict[str, Any]:
        session = self._sessions.get(session_name)
        if session is None:
            raise SessionDoesNotExistError(f"session {session_name!r} does not exist")
        limit = self._executor.config.timeout if timeout is None else timeout
        output, exit_code, timed_out = session.run(command, timeout=limit)
        if timed_out:
            return {
                "output": output,
                "returncode": -1,
                "exception_info": f"Command timed out after {limit} seconds",
                "extra": {"timed_out": True, "exception_type": "CommandTimeoutError"},
            }
        return {"output": output, "returncode": exit_code, "exception_info": ""}

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        if self._closed:
            return IsAliveResponse(is_alive=False, message="Runtime closed")
        if not self._sessions:
            return IsAliveResponse(is_alive=True)
        for name, session in self._sessions.items():
            if not session.is_alive():
                return IsAliveResponse(is_alive=False, message=f"Session {name!r} is not alive")
        return IsAliveResponse(is_alive=True)

    async def create_session(self, request: CreateSessionRequest) -> CreateSessionResponse:
        self._ensure_initialized()
        if request.session in self._sessions:
            raise SessionExistsError(f"session {request.session} already exists")
        if not isinstance(request, CreateBashSessionRequest):
            raise ValueError(f"unknown session type: {request!r}")
        if self._is_local:
            local_env = dict(os.environ) | dict(getattr(self._executor.config, "env", None) or {})
            session: _LocalBashSession | _HarborBashSession = _LocalBashSession(
                session_dir=Path(self.session_dir),
                workdir=self._workdir,
                env=local_env,
                virtual_root=self.virtual_root,
            )
        else:
            session = _HarborBashSession(
                self._executor,
                session_dir=self.session_dir,
                virtual_root=self.virtual_root,
            )
        output = session.start(list(request.startup_source), request.startup_timeout)
        self._sessions[request.session] = session
        return CreateBashSessionResponse(output=output)

    async def run_in_session(self, action: Action) -> Observation:
        if action.session not in self._sessions:
            raise SessionDoesNotExistError(f"session {action.session!r} does not exist")
        if isinstance(action, BashInterruptAction):
            output = self._sessions[action.session].interrupt()
            return BashObservation(output=output, exit_code=0)
        if not isinstance(action, BashAction):
            raise ValueError(f"Unsupported session action: {action!r}")

        self.last_stop_decision = None
        self.last_execution_result = None
        rewritten = _rewrite_root_command(action.command, self.virtual_root)
        payload = {"command": rewritten, "tool": "bash", "_in_session": True, "_session": action.session}
        try:
            result = self.execution_env.execute(payload, cwd="", timeout=action.timeout)
        except StopDecision as decision:
            self.last_stop_decision = decision
            raise
        self.last_execution_result = result
        extra = result.get("extra") or {}
        timed_out = bool(extra.get("timed_out"))
        returncode = result.get("returncode")
        raw_output = result.get("output", "")

        if not timed_out and action.check == "raise" and returncode not in (0, None):
            msg = f"Command {action.command!r} failed with exit code {returncode}. Here is the output:\n{raw_output!r}"
            if action.error_msg:
                msg = f"{action.error_msg}: {msg}"
            raise NonZeroExitCodeError(msg)

        obs_output = _translate_plain_submission(raw_output, returncode, timed_out) if self.plain_submission_marker else raw_output
        obs_exit_code = None if (action.check == "ignore" and not timed_out) else returncode
        return BashObservation(
            output=obs_output,
            exit_code=obs_exit_code,
            failure_reason=result.get("exception_info", "") or ("timeout" if timed_out else ""),
        )

    async def close_session(self, request: CloseSessionRequest) -> CloseSessionResponse:
        if request.session not in self._sessions:
            raise SessionDoesNotExistError(f"session {request.session!r} does not exist")
        session = self._sessions.pop(request.session)
        session.close()
        return CloseBashSessionResponse()

    async def execute(self, command: Command) -> CommandResponse:
        self._ensure_initialized()
        mapped_cmd = _rewrite_root_command(command.command, self.virtual_root)
        mapped_cwd = _map_root_path(command.cwd, self.virtual_root) if command.cwd else None
        mapped_env = (
            {k: _rewrite_root_command(str(v), self.virtual_root) for k, v in command.env.items()}
            if command.env is not None
            else None
        )
        if self._is_local:
            cwd = mapped_cwd or (self._workdir if os.path.isdir(self._workdir) else None)
            try:
                completed = subprocess.run(
                    mapped_cmd,
                    shell=command.shell,
                    timeout=command.timeout,
                    env=mapped_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT if command.merge_output_streams else subprocess.PIPE,
                    cwd=cwd,
                )
            except subprocess.TimeoutExpired as error:
                raise CommandTimeoutError(f"Timeout ({command.timeout}s) exceeded while running command") from error
            resp = CommandResponse(
                stdout=completed.stdout.decode("utf-8", errors="replace"),
                stderr=completed.stderr.decode("utf-8", errors="replace") if completed.stderr is not None else "",
                exit_code=completed.returncode,
            )
        else:
            spec = json.dumps(
                {
                    "command": mapped_cmd,
                    "shell": command.shell,
                    "timeout": command.timeout,
                    "env": mapped_env,
                    "cwd": mapped_cwd,
                    "merge": command.merge_output_streams,
                }
            )
            spec_b64 = base64.b64encode(spec.encode("utf-8")).decode("ascii")
            runner = (
                "import base64, json, os, subprocess, sys\n"
                f"cfg = json.loads(base64.b64decode({spec_b64!r}))\n"
                "cwd = cfg['cwd'] if (cfg['cwd'] and os.path.isdir(cfg['cwd'])) else None\n"
                "try:\n"
                "    p = subprocess.run(cfg['command'], shell=cfg['shell'], timeout=cfg['timeout'], env=cfg['env'], "
                "stdout=subprocess.PIPE, stderr=subprocess.STDOUT if cfg['merge'] else subprocess.PIPE, cwd=cwd)\n"
                "    out = {'timed_out': False, 'stdout': base64.b64encode(p.stdout).decode('ascii'), "
                "'stderr': base64.b64encode(p.stderr or b'').decode('ascii'), 'exit_code': p.returncode}\n"
                "except subprocess.TimeoutExpired:\n"
                "    out = {'timed_out': True}\n"
                "print(json.dumps(out))\n"
            )
            exec_timeout = None if command.timeout is None else max(10.0, float(command.timeout) + 5.0)
            res = self._executor.execute({"command": shlex.join(["python3", "-c", runner])}, timeout=exec_timeout)
            if res.get("returncode") != 0:
                raise RuntimeError(f"Remote execute failed: {res.get('output', '')}")
            payload = json.loads((res.get("output") or "").strip())
            if payload.get("timed_out"):
                raise CommandTimeoutError(f"Timeout ({command.timeout}s) exceeded while running command")
            resp = CommandResponse(
                stdout=base64.b64decode(payload["stdout"]).decode("utf-8", errors="replace"),
                stderr=base64.b64decode(payload["stderr"]).decode("utf-8", errors="replace"),
                exit_code=payload["exit_code"],
            )
        if command.check and resp.exit_code != 0:
            msg = (
                f"Command {command.command!r} failed with exit code {resp.exit_code}. "
                f"Stdout:\n{resp.stdout!r}\nStderr:\n{resp.stderr!r}"
            )
            if command.error_msg:
                msg = f"{command.error_msg}: {msg}"
            raise NonZeroExitCodeError(msg)
        return resp

    async def read_file(self, request: ReadFileRequest) -> ReadFileResponse:
        self._ensure_initialized()
        mapped = _map_root_path(request.path, self.virtual_root)
        if self._is_local:
            content = Path(mapped).read_text(encoding=request.encoding, errors=request.errors)
            return ReadFileResponse(content=content)
        reader = (
            "import base64, pathlib, sys\n"
            f"p = pathlib.Path({mapped!r})\n"
            "if not p.exists():\n"
            "    sys.exit(2)\n"
            f"text = p.read_text(encoding={request.encoding!r}, errors={request.errors!r})\n"
            "sys.stdout.write(base64.b64encode(text.encode('utf-8')).decode('ascii'))\n"
        )
        res = self._executor.execute({"command": shlex.join(["python3", "-c", reader])}, timeout=15)
        if res.get("returncode") == 2:
            raise FileNotFoundError(request.path)
        if res.get("returncode") != 0:
            raise OSError(f"Failed to read remote file {request.path}: {res.get('output', '')}")
        content = base64.b64decode(res.get("output", "").strip()).decode("utf-8")
        return ReadFileResponse(content=content)

    async def write_file(self, request: WriteFileRequest) -> WriteFileResponse:
        self._ensure_initialized()
        mapped = _map_root_path(request.path, self.virtual_root)
        if self._is_local:
            target = Path(mapped)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(request.content, encoding="utf-8")
            return WriteFileResponse()
        data = request.content.encode("utf-8")
        if not data:
            code = (
                f"import pathlib; p=pathlib.Path({mapped!r}); "
                "p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'')"
            )
            res = self._executor.execute({"command": shlex.join(["python3", "-c", code])}, timeout=15)
            if res.get("returncode") != 0:
                raise OSError(f"Failed to write remote file {request.path}: {res.get('output', '')}")
            return WriteFileResponse()
        for offset in range(0, len(data), _UPLOAD_CHUNK_BYTES):
            chunk_b64 = base64.b64encode(data[offset : offset + _UPLOAD_CHUNK_BYTES]).decode("ascii")
            mode = "wb" if offset == 0 else "ab"
            code = (
                f"import base64, pathlib; p=pathlib.Path({mapped!r}); "
                f"p.parent.mkdir(parents=True, exist_ok=True); "
                f"f=open(p, {mode!r}); f.write(base64.b64decode({chunk_b64!r})); f.close()"
            )
            res = self._executor.execute({"command": shlex.join(["python3", "-c", code])}, timeout=15)
            if res.get("returncode") != 0:
                raise OSError(f"Failed to write remote file {request.path}: {res.get('output', '')}")
        return WriteFileResponse()

    async def upload(self, request: UploadRequest) -> UploadResponse:
        self._ensure_initialized()
        src = Path(request.source_path)
        mapped = _map_root_path(request.target_path, self.virtual_root)
        if self._is_local:
            dst = Path(mapped)
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            return UploadResponse()

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            if src.is_dir():
                tar.add(src, arcname=".")
                dest_dir = mapped
            else:
                tar.add(src, arcname=Path(mapped).name)
                dest_dir = str(Path(mapped).parent)
        archive = buf.getvalue()
        remote_tar = f"{self.session_dir}/upload_{uuid.uuid4().hex[:8]}.tar.gz"
        for offset in range(0, len(archive), _UPLOAD_CHUNK_BYTES):
            chunk_b64 = base64.b64encode(archive[offset : offset + _UPLOAD_CHUNK_BYTES]).decode("ascii")
            mode = "wb" if offset == 0 else "ab"
            code = (
                f"import base64, pathlib; pathlib.Path({self.session_dir!r}).mkdir(parents=True, exist_ok=True); "
                f"f=open({remote_tar!r}, {mode!r}); f.write(base64.b64decode({chunk_b64!r})); f.close()"
            )
            res = self._executor.execute({"command": shlex.join(["python3", "-c", code])}, timeout=30)
            if res.get("returncode") != 0:
                raise OSError(f"Failed uploading chunk to {request.target_path}: {res.get('output', '')}")
        extract_code = (
            "import os, pathlib, tarfile; "
            f"pathlib.Path({dest_dir!r}).mkdir(parents=True, exist_ok=True); "
            f"tarfile.open({remote_tar!r}, 'r:gz').extractall({dest_dir!r}); "
            f"os.unlink({remote_tar!r})"
        )
        res = self._executor.execute({"command": shlex.join(["python3", "-c", extract_code])}, timeout=30)
        if res.get("returncode") != 0:
            raise OSError(f"Failed extracting upload to {request.target_path}: {res.get('output', '')}")
        return UploadResponse()

    async def close(self) -> CloseResponse:
        if self._closed:
            return CloseResponse()
        self._closed = True
        for name in list(self._sessions):
            session = self._sessions.pop(name)
            try:
                session.close()
            except Exception:
                pass
        if self._is_local:
            if self._local_temp_dir is not None:
                try:
                    self._local_temp_dir.cleanup()
                except OSError:
                    pass
                self._local_temp_dir = None
        elif self._initialized and self.session_dir:
            try:
                self._executor.execute({"command": f"rm -rf {shlex.quote(self.session_dir)}"}, timeout=5)
            except Exception:
                pass
        return CloseResponse()


class ExecutorDeployment(AbstractDeployment):
    """SWE-ReX AbstractDeployment wrapping PersistentBashRuntime over a neutral Executor."""

    def __init__(
        self,
        executor: Executor,
        *,
        workdir: str | Path | None = None,
        timeout_template: str = DEFAULT_TIMEOUT_TEMPLATE,
        archive_observations: bool = False,
        plain_submission_marker: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self._executor = executor
        self._workdir = workdir
        self._timeout_template = timeout_template
        self._archive_observations = archive_observations
        self._plain_submission_marker = plain_submission_marker
        self.logger = logger or logging.getLogger(__name__)
        self._hooks = CombinedDeploymentHook()
        self._runtime: PersistentBashRuntime | None = None

    def add_hook(self, hook: DeploymentHook) -> None:
        self._hooks.add_hook(hook)

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        if self._runtime is None:
            return IsAliveResponse(is_alive=False, message="Deployment not started")
        return await self._runtime.is_alive(timeout=timeout)

    async def start(self, *args: Any, **kwargs: Any) -> None:
        if self._runtime is not None:
            return
        runtime = PersistentBashRuntime(
            self._executor,
            workdir=self._workdir,
            timeout_template=self._timeout_template,
            archive_observations=self._archive_observations,
            plain_submission_marker=self._plain_submission_marker,
            logger=self.logger,
        )
        runtime._ensure_initialized()
        self._runtime = runtime

    async def stop(self, *args: Any, **kwargs: Any) -> None:
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            await runtime.close()

    @property
    def runtime(self) -> PersistentBashRuntime:
        if self._runtime is None:
            raise DeploymentNotStartedError()
        return self._runtime

    @property
    def execution_env(self) -> ExecutionEnvironment:
        return self.runtime.execution_env

    @property
    def last_stop_decision(self) -> StopDecision | None:
        return None if self._runtime is None else self._runtime.last_stop_decision

    @property
    def last_execution_result(self) -> dict[str, Any] | None:
        return None if self._runtime is None else self._runtime.last_execution_result

    def reset_execution_metrics(self) -> None:
        if self._runtime is not None:
            self._runtime.reset_execution_metrics()
