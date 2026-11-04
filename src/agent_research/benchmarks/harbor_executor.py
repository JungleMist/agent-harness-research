"""Synchronous executor backed exclusively by async Harbor exec; harness neutral."""
import asyncio
import threading
from types import SimpleNamespace


class HarborExecutor:
    def __init__(self, environment, loop, cwd="/workspace", timeout=15):
        self.environment = environment
        self.loop = loop
        self.config = SimpleNamespace(cwd=cwd, timeout=timeout)
        self.stopped = threading.Event()
        self.pending = None

    def execute(self, action, cwd="", *, timeout=None):
        if self.stopped.is_set():
            raise RuntimeError("Harbor trial cancelled")
        limit = timeout or self.config.timeout
        future = asyncio.run_coroutine_threadsafe(
            self.environment.exec(command=action["command"], cwd=cwd or self.config.cwd,
                                  timeout_sec=limit), self.loop)
        self.pending = future
        try:
            result = future.result(timeout=limit + 5)
        except BaseException:
            future.cancel()
            raise
        finally:
            self.pending = None
        return {"output": (result.stdout or "") + (result.stderr or ""),
                "returncode": result.return_code, "exception_info": ""}

    def cancel(self):
        self.stopped.set()
        if self.pending is not None:
            self.pending.cancel()

    def get_template_vars(self, **kwargs):
        return {"cwd": self.config.cwd, "timeout": self.config.timeout, **kwargs}

    def serialize(self):
        return {"info": {"config": {"environment": {"cwd": self.config.cwd, "timeout": self.config.timeout},
                                    "environment_type": f"{type(self).__module__}.{type(self).__name__}"}}}
