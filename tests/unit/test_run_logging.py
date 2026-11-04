import asyncio
import os
import re
import subprocess
import sys

import pytest
from agent_research.common.run_logging import monitor_run, raw_run


def test_raw_output_is_live_without_events_or_heartbeat(tmp_path, capsys):
    original = (sys.stdout, sys.stderr)

    async def exercise():
        async with raw_run(tmp_path) as log:
            print("Retrying LM request: attempt 1/20 failed (Timeout)")
            print("partial stderr", end="", file=sys.stderr)
            assert "partial stderr" in (tmp_path / "run.log").read_text()
            before = (tmp_path / "run.log").read_text()
            await asyncio.sleep(0.04)
            assert (tmp_path / "run.log").read_text() == before
            log.save_result([{"rewards": {"reward": 0.0}}])

    asyncio.run(exercise())
    assert (sys.stdout, sys.stderr) == original
    captured = capsys.readouterr()
    text = (tmp_path / "run.log").read_text()
    assert text.startswith("Retrying LM request") and "HEARTBEAT" not in text and "RUN_" not in text
    assert captured.out == "" and captured.err.startswith("Retrying LM request")
    assert '"reward": 0.0' in text


def test_timestamped_dataset_events_append_without_timer(tmp_path, capsys):
    original = (sys.stdout, sys.stderr)
    async def exercise():
        async with monitor_run(tmp_path, "dataset-test") as log:
            log.event("[task] first\nsecond")
    asyncio.run(exercise())
    first = (tmp_path / "run.log").read_text()
    asyncio.run(exercise())
    text = (tmp_path / "run.log").read_text()
    assert text.startswith(first) and text.count("RUN_START") == 2
    assert all(re.match(r"^\[\d{4}-\d{2}-\d{2}T", line) for line in text.splitlines())
    assert "HEARTBEAT" not in text
    assert capsys.readouterr().err == text
    assert (sys.stdout, sys.stderr) == original


def test_raw_failure_and_cancellation_restore_streams(tmp_path):
    original = (sys.stdout, sys.stderr)
    async def exercise(error):
        async with raw_run(tmp_path):
            raise error
    for error in (RuntimeError("test failure"), asyncio.CancelledError()):
        with pytest.raises(type(error)):
            asyncio.run(exercise(error))
        assert (sys.stdout, sys.stderr) == original
    text = (tmp_path / "run.log").read_text()
    assert "RuntimeError: test failure" in text and "CancelledError" in text
    assert "RUN_ABORTED" not in text


def test_existing_redirection_to_run_log_is_not_duplicated(tmp_path, monkeypatch):
    with (tmp_path / "run.log").open("w", encoding="utf-8") as redirected:
        monkeypatch.setattr(sys, "stderr", redirected)
        async def exercise():
            async with raw_run(tmp_path) as log:
                assert not log.owns_file
                print("exactly-once", file=sys.stderr)
                log.save_result({"ignored": "already redirected"})
        asyncio.run(exercise())
        redirected.write("final-output\n")
    assert (tmp_path / "run.log").read_text() == "exactly-once\nfinal-output\n"


def test_single_task_captures_native_output_and_keeps_final_stdout_json(tmp_path):
    # Real FDs catch native/subprocess stderr and handlers made before redirection.
    script = '''import asyncio, json, os, subprocess, sys
from pathlib import Path
from agent_research.common.run_logging import raw_run
async def run():
    async with raw_run(Path(sys.argv[1])) as log:
        subprocess.run([sys.executable, "-c", "import sys; print('fatal: bad revision HEAD', file=sys.stderr)"])
        print("Retrying LM request: attempt 1/20 failed (Timeout)", file=sys.stderr)
        os.write(1, b"native stdout\\n")
        log.save_result([{"rewards": {"reward": 0.0}}])
asyncio.run(run())
print(json.dumps([{"rewards": {"reward": 0.0}}], indent=2))
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "run.log").read_text()
    import json
    assert json.loads(result.stdout) == [{"rewards": {"reward": 0.0}}]
    for raw in ("fatal: bad revision HEAD", "Retrying LM request", "native stdout"):
        assert text.count(raw) == result.stderr.count(raw) == 1
    assert text.endswith(result.stdout) and "HEARTBEAT" not in text and "RUN_START" not in text
