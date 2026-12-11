"""Exercise the actual CodeBuddy 2.109.3 CLI against a deterministic loopback model."""
import argparse
import json
import os
import platform
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


VERSION = "2.109.3"
WRITE = "printf verified > evidence.txt"
SLOW = "sleep 2 && printf late >> late.txt"


def action(number, command):
    return {
        "index": number, "id": f"call-{number}", "type": "function",
        "function": {"name": "Bash", "arguments": json.dumps({
            "command": command, "description": "Exercise the fixed CLI's command lifecycle"
        })},
    }


def run_case(cli, directory, scenario):
    directory.mkdir()
    evidence = {"scenario": scenario, "requests": [], "events": []}
    commands = {
        "success": [WRITE],
        "max_turns": [WRITE],
        "timeout_batch": [SLOW, SLOW, SLOW, WRITE],
        "stop_at_third": [SLOW, SLOW, SLOW, WRITE],
        "hooks": [SLOW, SLOW, SLOW, WRITE],
        "signal": ["kill -TERM $$"],
    }[scenario]

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            evidence["requests"].append({
                "path": self.path, "model": request["model"],
                "roles": [m["role"] for m in messages],
                "tool_names": [t["function"]["name"] for t in request["tools"]],
                "result_ids": [m.get("tool_call_id") for m in messages if m["role"] == "tool"],
            })
            first = len(evidence["requests"]) == 1
            delta = {"role": "assistant"}
            if first:
                delta["tool_calls"] = [action(i, cmd) for i, cmd in enumerate(commands)]
            else:
                delta["content"] = "Finished"
            response_id = f"completion-{len(evidence['requests'])}"
            chunks = []
            for body, finish in [(delta, None), ({}, "tool_calls" if first else "stop")]:
                chunk = {"id": response_id, "object": "chat.completion.chunk", "model": "probe",
                         "created": 1, "choices": [{"delta": body, "index": 0, "finish_reason": finish}]}
                if finish:
                    chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
                chunks.append("data: " + json.dumps(chunk) + "\n\n")
            data = ("".join(chunks) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        root = Path(temp)
        work = root / "workspace"
        work.mkdir()
        config = root / ".codebuddy"
        config.mkdir()
        url = f"http://127.0.0.1:{server.server_port}"
        model = {"id": "probe", "name": "probe", "vendor": "OpenAI", "apiKey": "dummy",
                 "url": url + "/v1/chat/completions", "maxInputTokens": 64000, "maxOutputTokens": 2048,
                 "supportsToolCall": True}
        (config / "models.json").write_text(json.dumps({"models": [model], "availableModels": ["probe"]}))
        env = {"HOME": temp, "PATH": os.environ["PATH"], "CODEBUDDY_CONFIG_DIR": str(config),
               "CODEBUDDY_API_KEY": "dummy", "CODEBUDDY_BASE_URL": url, "CODEBUDDY_SMALL_FAST_MODEL": "probe",
               "CODEBUDDY_BIG_SLOW_MODEL": "probe", "HTTP_PROXY": "http://127.0.0.1:1",
               "HTTPS_PROXY": "http://127.0.0.1:1", "NO_PROXY": "127.0.0.1", "DISABLE_AUTOUPDATER": "1",
               "BASH_DEFAULT_TIMEOUT_MS": "250", "BASH_MAX_TIMEOUT_MS": "250",
               "CODEBUDDY_BASH_AUTO_BACKGROUND_DISABLED": "1"}
        if scenario == "hooks":
            # Inspect exactly what synchronous native tool hooks can see before the next tool.
            hook_script = root / "record.py"
            hook_script.write_text(
                "import json, sys\n"
                "with open(sys.argv[1], 'a') as f: f.write(json.dumps(json.load(sys.stdin)) + '\\n')\n"
            )
            hook_command = shlex.join(["python3", str(hook_script), str(root / "hook-events")])
            hooks = {event: [{"matcher": "Bash", "hooks": [{"type": "command", "command": hook_command}]}]
                     for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure")}
            (config / "settings.json").write_text(json.dumps({"hooks": hooks}))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cmd = [cli, "-p", "--verbose", "--output-format", "stream-json", "--model", "probe",
               "--max-turns", "1" if scenario == "max_turns" else "6", "--strict-mcp-config", "--tools", "Bash", "--allowedTools", "Bash",
               "--", "Perform the scripted test operations."]
        try:
            with subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  stdin=subprocess.DEVNULL, start_new_session=True, text=True) as proc:
                try:
                    if scenario == "stop_at_third":
                        # Observe stdout as each event arrives, without waiting for the next HTTP request.
                        lines = []
                        interrupted = 0
                        def monitor():
                            nonlocal interrupted
                            for line in proc.stdout:
                                lines.append(line)
                                event = json.loads(line)
                                for item in event.get("message", {}).get("content", []):
                                    raw = item.get("_meta", {}).get("rawResponse", {})
                                    if item["type"] == "tool_result" and raw.get("interrupted"):
                                        interrupted += 1
                                        if interrupted == 3:
                                            evidence["marker_at_third"] = (work / "evidence.txt").exists()
                                            os.killpg(proc.pid, signal.SIGKILL)
                                            return
                        reader = Thread(target=monitor, daemon=True)
                        reader.start()
                        proc.wait(timeout=45)
                        reader.join(timeout=2)
                        stdout = "".join(lines)
                    else:
                        stdout, _ = proc.communicate(timeout=45)
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if scenario == "hooks":
                records = (root / "hook-events").read_text().splitlines() if (root / "hook-events").exists() else []
                evidence["hooks"] = [{k: v for k, v in json.loads(line).items()
                                      if k in ("hook_event_name", "tool_use_id", "tool_response", "error", "is_interrupt")}
                                     for line in records]
            evidence["returncode"] = proc.returncode
            for line in stdout.splitlines():
                event = json.loads(line)
                entry = {"type": event["type"]}
                if event["type"] in ("user", "assistant"):
                    entry["content"] = event["message"]["content"]
                elif event["type"] == "result":
                    entry.update({k: event[k] for k in ("subtype", "is_error", "num_turns", "usage", "errors") if k in event})
                evidence["events"].append(entry)
            evidence["marker"] = (work / "evidence.txt").read_text() if (work / "evidence.txt").exists() else None
            evidence["late_write"] = (work / "late.txt").exists()
        finally:
            server.shutdown()
            thread.join()
    (directory / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cli = args.cli.resolve()
    version = subprocess.check_output([cli, "--version"], text=True).strip()
    if version != VERSION:
        raise ValueError(f"Expected {VERSION}, got {version!r}")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"codebuddy_version": version, "node_version": subprocess.check_output(
        ["node", "--version"], text=True).strip(), "platform": platform.system(), "machine": platform.machine()}
    for name in ("success", "max_turns", "signal", "timeout_batch", "stop_at_third", "hooks"):
        result = run_case(cli, args.output / name, name)
        print(name, "requests", len(result["requests"]), "marker", result["marker"], flush=True)
        if not result["requests"] or any(request["model"] != "probe" or request["tool_names"] != ["Bash"]
                                         for request in result["requests"]):
            raise RuntimeError(f"Unexpected request contract. Inspect {args.output / name}")
        if name == "success":
            if (result["marker"] != "verified" or result["events"][-1].get("subtype") != "success"
                    or result["requests"][-1]["result_ids"] != ["call-0"]):
                raise RuntimeError("File write, tool correlation or terminal result failed")
        if name == "max_turns" and "Max turns (1) exceeded" not in result["events"][-1].get("errors", []):
            raise RuntimeError("Unrecognized turn-limit result")
        if name == "stop_at_third":
            if "marker_at_third" not in result:
                raise RuntimeError("Missing third interruption observation")
            summary["fourth_write_visible_at_third_timeout"] = result["marker_at_third"]
    incompatible = summary["fourth_write_visible_at_third_timeout"]
    summary["qualification"] = "failed_native_command_order" if incompatible else "requires_further_verification"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if incompatible else 0


if __name__ == "__main__":
    raise SystemExit(main())
