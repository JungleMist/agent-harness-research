"""Standalone stdlib worker copied into the task container. Host RPC uses stdin/stdout."""
from collections import deque
import json
import os
from pathlib import Path
import queue
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUTPUT_LOCK = threading.Lock()


def emit(kind, value):
    with OUTPUT_LOCK:
        print(json.dumps({"kind": kind, "value": value}), flush=True)


def parse_stream_line(line, secret):
    """Parse one CLI stdout line as an event; ignore non-JSON noise lines."""
    stripped = line.strip()
    if not stripped:
        return None
    try:
        # A CLI event may echo its model configuration. Remove trial credentials here.
        return json.loads(stripped.replace(secret, "[redacted]"))
    except json.JSONDecodeError:
        print(f"Ignoring non-JSON CodeBuddy stdout line: {stripped[:200]!r}", file=sys.stderr, flush=True)
        return None


def record_hook(directory):
    record = json.load(sys.stdin)
    # Store only terminal outcome metadata, in separate files for parallel completions.
    item = {k: record.get(k) for k in ("tool_use_id", "tool_name", "hook_event_name")}
    raw = record.get("tool_response")
    if isinstance(raw, dict):
        item["tool_response"] = {k: raw.get(k) for k in ("exitCode", "signal", "interrupted")}
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
        json.dump(item, f)
    os.rename(f.name, f.name + ".json")


def run(options):
    cli = options["cli"]
    tools = "Bash,Read,Write,Edit,Glob,Grep"
    with tempfile.TemporaryDirectory(prefix="codebuddy-trial-") as temp:
        config = Path(temp) / ".codebuddy"
        config.mkdir()
        hooks = Path(temp) / "hooks"
        hooks.mkdir()
        def outcomes():
            rows = (json.loads(f.read_text()) for f in hooks.glob("*.json"))
            return {row["tool_use_id"]: row for row in rows}

        secret = secrets.token_hex(24)
        request_lock = threading.Lock()
        finished = threading.Event()
        replies = queue.Queue()

        def stdin_reader():
            try:
                while True:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    replies.put(line)
            finally:
                finished.set()
                replies.put(None)

        threading.Thread(target=stdin_reader, daemon=True).start()

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + secret:
                    self.send_error(403)
                    return
                with request_lock:
                    if finished.is_set():
                        self.send_error(409)
                        return
                    request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    frame = {"request": request, "outcomes": outcomes()}
                    if options.get("viewer"):
                        # The CLI's execution shell can reset PATH on startup.
                        frame["viewer_path"] = str(viewer)
                    emit("request", frame)
                    line = replies.get()
                    reply = json.loads(line) if line else {"stop": True}
                    if reply.get("stop"):
                        finished.set()
                        self.send_error(409)
                        return
                    body = reply["response"]
                    message = dict(body["choices"][0]["message"])
                    for i, call in enumerate(message.get("tool_calls") or []):
                        call["index"] = i
                    chunks = []
                    for delta, finish in ((message, None), ({}, body["choices"][0]["finish_reason"])):
                        chunk = {"id": body["id"], "model": "trial", "object": "chat.completion.chunk",
                                 "created": 1, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        if finish and body.get("usage"):
                            chunk["usage"] = body["usage"]
                        chunks.append("data: " + json.dumps(chunk) + "\n\n")
                    payload = ("".join(chunks) + "data: [DONE]\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            model = dict(id="trial", name="trial", vendor="OpenAI", apiKey=secret,
                         url=url + "/v1/chat/completions", supportsToolCall=True,
                         maxInputTokens=options["input"], maxOutputTokens=options["output"])
            (config / "models.json").write_text(json.dumps({"models": [model], "availableModels": ["trial"]}))
            hook = shlex.join([sys.executable, str(Path(__file__).resolve()), "hook", str(hooks)])
            settings = {"permissions": {"allow": tools.split(",")}, "autoCompactEnabled": False, "hooks": {
                key: [{"matcher": name, "hooks": [{"type": "command", "command": hook}]} for name in tools.split(",")]
                for key in ("PostToolUse", "PostToolUseFailure")}}
            (config / "settings.json").write_text(json.dumps(settings))
            cmd_ms = str(options["command_timeout"] * 1000)
            env = {"PATH": os.environ["PATH"], "HOME": temp, "CODEBUDDY_CONFIG_DIR": str(config),
                   "CODEBUDDY_API_KEY": secret, "CODEBUDDY_BASE_URL": url, "CODEBUDDY_SMALL_FAST_MODEL": "trial",
                   "CODEBUDDY_BIG_SLOW_MODEL": "trial", "DISABLE_AUTOUPDATER": "1",
                   "HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1",
                   "NO_PROXY": "127.0.0.1", "BASH_MAX_TIMEOUT_MS": cmd_ms, "BASH_DEFAULT_TIMEOUT_MS": cmd_ms,
                   "CODEBUDDY_BASH_AUTO_BACKGROUND_DISABLED": "1",
                   "LANG": os.environ.get("LANG", "C.UTF-8")}
            if "LC_ALL" in os.environ:
                env["LC_ALL"] = os.environ["LC_ALL"]
            version = subprocess.check_output([cli, "--version"], env=env, text=True, timeout=10).strip()
            if version != "2.109.3":
                raise ValueError(f"Expected CodeBuddy 2.109.3, found {version}")
            if options.get("viewer"):
                viewer = Path(temp) / "view_xlsx"
                viewer.write_text(options["viewer"])
                viewer.chmod(0o700)
                env["PATH"] = temp + os.pathsep + env["PATH"]
            cmd = [cli, "-p", "--verbose", "--output-format", "stream-json", "--strict-mcp-config",
                   "--settings", str(config / "settings.json"), "--setting-sources", "user", "--model", "trial", "--tools", tools, "--allowedTools", *tools.split(","),
                   "--append-system-prompt", options["system"]]
            if options["steps"]:
                cmd += ["--max-turns", str(options["steps"])]
            cmd += ["--", options["task"]]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, start_new_session=True, text=True) as proc:
                def terminate():
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                def stop_after_batch():
                    finished.wait()
                    terminate()
                threading.Thread(target=stop_after_batch, daemon=True).start()
                stderr_tail = deque(maxlen=64)
                def drain_stderr():
                    if proc.stderr is None:
                        return
                    for err_line in proc.stderr:
                        stderr_tail.append(err_line.replace(secret, "[redacted]"))
                stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
                stderr_thread.start()
                # The host enforces the wall budget and sends a clean stop over stdin; keep
                # this process-local timer as a backstop so it cannot race that exchange.
                timer = threading.Timer(options["wall"] + 30, terminate) if options["wall"] else None
                if timer:
                    timer.start()
                try:
                    for line in proc.stdout:
                        event = parse_stream_line(line, secret)
                        if event is None:
                            continue
                        emit("event", event)
                    code = proc.wait()
                    stderr_thread.join(timeout=1)
                    done_frame = {"returncode": code, "outcomes": outcomes()}
                    stderr_text = "".join(stderr_tail)[-4096:].strip()
                    if stderr_text:
                        done_frame["stderr"] = stderr_text
                    emit("done", done_frame)
                finally:
                    terminate()
                    finished.set()
                    if timer:
                        timer.cancel()
                    server.shutdown()


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "hook":
        record_hook(sys.argv[2])
    else:
        run(json.loads(sys.stdin.readline()))
