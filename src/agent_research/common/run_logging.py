"""Raw per-task output and timestamped, append-only dataset logs; no timers."""
from contextlib import asynccontextmanager, contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime
import codecs
import os
import select
import sys
import threading
import traceback
from zoneinfo import ZoneInfo


class RunLog:
    def __init__(self, path):
        self.path = path
        self.terminal = sys.stderr
        try:
            redirected = path.exists() and os.path.samestat(path.stat(), os.fstat(sys.stderr.fileno()))
        except (OSError, ValueError, AttributeError):
            redirected = False
        self.owns_file = not redirected
        self.file = path.open("a", encoding="utf-8", buffering=1) if self.owns_file else sys.stderr
        if redirected:
            self.terminal = None
        self.lock = threading.RLock()
        self.result = None

    def write(self, text):
        with self.lock:
            self.file.write(text)
            self.file.flush()
            if self.terminal is not None:
                self.terminal.write(text)
                self.terminal.flush()
        return len(text)

    def flush(self):
        with self.lock:
            self.file.flush()
            if self.terminal is not None:
                self.terminal.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def event(self, message):
        # Prefix every line, including multiline exceptions and subprocess chunks.
        for line in str(message).splitlines() or [""]:
            stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
            self.write(f"[{stamp}] {line}\n")

    def save_result(self, result):
        """The CLI prints its final JSON to stdout after restoring its streams."""
        if self.owns_file:
            self.result = result

    def close(self):
        if self.result is not None:
            import json
            self.file.write(json.dumps(self.result, indent=2) + "\n")
            self.file.flush()
        if self.owns_file:
            self.file.close()
        else:
            self.flush()


@asynccontextmanager
async def monitor_run(output, description):
    """Dataset events only: terminal and root run.log receive identical timestamps."""
    log = RunLog(output / "run.log")
    try:
        log.event(f"RUN_START {description} output={output}")
        try:
            yield log
        except BaseException as error:
            log.event(f"RUN_ABORTED {type(error).__name__}: {error}")
            raise
        else:
            log.event("RUN_END")
    finally:
        log.close()


@contextmanager
def _native_output(log):
    """Also tee fd output from git/native code and existing logging handlers."""
    try:
        standard_fds = sys.stdout.fileno() == 1 and sys.stderr.fileno() == 2
    except (OSError, ValueError, AttributeError):
        standard_fds = False
    if not standard_fds or not log.owns_file:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    reader, writer = os.pipe()
    terminal = log.terminal
    mirror = os.fdopen(os.dup(saved[1]), "w", encoding="utf-8", buffering=1)
    log.terminal = mirror
    stopped = threading.Event()

    def relay():
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            ready, _, _ = select.select([reader], [], [], 0.05)
            if ready:
                chunk = os.read(reader, 8192)
                if not chunk:
                    break
                log.write(decoder.decode(chunk))
            elif stopped.is_set():
                break
        tail = decoder.decode(b"", final=True)
        if tail:
            log.write(tail)

    thread = threading.Thread(target=relay, name="raw-run-log", daemon=True)
    try:
        os.dup2(writer, 1)
        os.dup2(writer, 2)
        os.close(writer)
        thread.start()
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved:
            os.close(fd)
        stopped.set()
        thread.join()
        os.close(reader)
        log.terminal = terminal
        mirror.close()


@asynccontextmanager
async def raw_run(output):
    """Single-task logs keep original text, without monitoring events or timestamps."""
    # Dataset parent captures the *whole* child process, including import errors
    # and final JSON. It alone owns tasks/<task>/run.log.
    if os.environ.get("AGENT_RESEARCH_BATCH_CHILD") == "1":
        yield None
        return
    log = RunLog(output / "run.log")
    try:
        with _native_output(log), redirect_stdout(log), redirect_stderr(log):
            try:
                yield log
            except BaseException:
                with log.lock:
                    log.file.write(traceback.format_exc())
                    log.file.flush()
                raise
    finally:
        log.close()
