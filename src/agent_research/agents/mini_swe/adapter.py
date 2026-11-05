"""Thin adapter around the pinned upstream DefaultAgent; no loop optimizations.

Package import (agents/mini_swe/__init__.py) has already pointed upstream's import-time
config/cache at .cache/ before minisweagent or litellm are imported here.
"""

from pathlib import Path
import time  # noqa: F401  (tests patch time.monotonic through this module)

from agent_research.agents.mini_swe.environment import ExecutorEnvironment, MiniExecutionEnvironment
from agent_research.agents.mini_swe.manifest import MANIFEST
from agent_research.common.config import compose_config, extension_options
from agent_research.common.llm import (REQUEST_DEFAULTS, DeadlineExceeded, RequestPolicy, load_project_env,
                                       resolve_cost_tracking, resolve_model_config, resolve_request_config, resolve_sampling_config)
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_COMMANDS, SMOKE_TASK, scripted_response
from agent_research.common.task_metrics import chat_trajectory_metrics
from dotenv import load_dotenv
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.exceptions import TimeExceeded

__all__ = ["ROOT", "SMOKE_TASK", "REQUEST_DEFAULTS", "SmokeModel", "CredentialSafeLitellmModel", "MiniSweAdapter"]


class SmokeModel(LitellmModel):
    """Deterministic responses, exercising upstream tool-call parsing without an API."""

    def __init__(self, commands=SMOKE_COMMANDS):
        super().__init__(model_name="openai/harness-smoke", cost_tracking="ignore_errors")
        self._commands = iter(commands)
        self._sequence = 0

    def _query(self, messages, **kwargs):
        self._sequence += 1
        return scripted_response(self.config.model_name, call=("bash", {"command": next(self._commands)}),
                                 call_id=f"smoke-{self._sequence}", content="Deterministic engineering smoke test.")


class CredentialSafeLitellmModel(LitellmModel):
    """Keep the API key out of the upstream serialized model configuration."""
    # Our request loop owns retries; disable the upstream outer retry loop.
    abort_exceptions = [BaseException]

    def __init__(self, *, api_key=None, retry_config=None, wall_time_limit=0, max_output_tokens=None, **kwargs):
        self._api_key = api_key
        self._policy = RequestPolicy(retry_config, wall_time_limit)
        self.max_output_tokens = max_output_tokens
        super().__init__(**kwargs)

    def _calculate_cost(self, response):
        result = super()._calculate_cost(response)
        # Upstream uses zero as its unknown-price placeholder in ignore_errors mode.
        return {**result, "cost_available": result["cost"] > 0}

    def _request(self, messages, **kwargs):
        """Transport extension point; the default retains the upstream bash tool."""
        # The declared cap applies on every provider; explicit kwargs win.
        if self.max_output_tokens:
            kwargs.setdefault("max_tokens", self.max_output_tokens)
        return super()._query(messages, **kwargs)

    def _query(self, messages, **kwargs):
        if self._api_key:
            kwargs["api_key"] = self._api_key
        try:
            return self._policy.call(lambda timeout: self._request(messages, **(kwargs | {"timeout": timeout})),
                                     self.config.model_kwargs.get("timeout", 300))
        except DeadlineExceeded as error:
            raise TimeExceeded({"role": "exit", "content": str(error),
                                "extra": {"exit_status": "TimeExceeded", "submission": ""}}) from None

    def serialize(self):
        data = super().serialize()
        data["info"]["config"]["model"]["retry"] = dict(self._policy.retry_config)
        data["info"]["request_attempts"] = self._policy.attempts
        data["info"]["request_events"] = list(self._policy.events)
        return data


class MiniSweAdapter:
    manifest = MANIFEST

    def __init__(self, config_path: Path | None = None, *,
                 model_config_path: Path | None = None, prompt_config_path: Path | None = None):
        load_project_env(ROOT, load_dotenv)
        self.config, self.config_sources = compose_config(config_path, model_config_path, prompt_config_path)
        if self.config["harness"]["name"] != MANIFEST.name:
            raise ValueError(f"Agent config selects harness {self.config['harness']['name']!r}, not {MANIFEST.name!r}")

    def resolve_model_config(self, model_name=None):
        return resolve_model_config(self.config.get("model"), model_name)

    def resolve_cost_tracking(self, base_url):
        return resolve_cost_tracking(self.config.get("model"), base_url)

    def resolve_request_config(self):
        return resolve_request_config(self.config.get("model"))

    def metrics(self, data):
        return chat_trajectory_metrics(data)

    def run(self, task: str, *, workdir: Path, output: Path, smoke: bool = False,
            model_name: str | None = None, environment=None, executor=None, step_limit: int | None = None):
        spreadsheet = extension_options(self.config, "spreadsheetbench_swe")
        baseline = spreadsheet is not None
        task_vars = {}
        # Generic smoke checks are transport/loop checks, not spreadsheet ablations.
        if baseline and smoke and spreadsheet.get("tools") == "bash_only":
            from agent_research.prompts.spreadsheetbench import task_context
            try:
                task_context(task)
            except ValueError:
                baseline = False
                task_vars = {"instruction": task, "spreadsheet_path": "(not applicable)", "output_path": "smoke.txt"}
        extra_model = {"max_output_tokens": self.config["model"].get("max_output_tokens")}
        agent_class = DefaultAgent
        if baseline:
            # Lazy imports preserve startup/cache initialization and leave the plain baseline untouched.
            from agent_research.agents.mini_swe.extensions import SpreadsheetModel, SpreadsheetAgent, ScriptedSpreadsheetModel
            from agent_research.agents.mini_swe.spreadsheet_tools import SpreadsheetEnvironment
            from agent_research.prompts.spreadsheetbench import task_context
            task_vars = task_context(task)
            prompts = self.config.get("prompts", {})
            required = {"next_step_template", "next_step_no_output_template", "next_step_truncated_observation_template", "command_cancelled_timeout_template"}
            if not required <= set(prompts):
                raise ValueError("Spreadsheet baseline needs its observation templates; select configs/prompts/spreadsheetbench_swe.yaml")
            extra_model |= {"harness": spreadsheet, "prompts": prompts,
                            "max_input_tokens": self.config["model"].get("max_input_tokens")}
            agent_class = SpreadsheetAgent
        if smoke and not baseline:
            model = SmokeModel()
        else:
            resolved = self.resolve_model_config(model_name) if not smoke else {"name": "openai/harness-smoke", "base_url": None, "api_key": None}
            transport = self.resolve_request_config()
            kwargs = {"timeout": transport["request_timeout"], "num_retries": 0,
                  **resolve_sampling_config(self.config.get("model"))}
            if resolved["base_url"]:
                kwargs["api_base"] = resolved["base_url"]
            model_class = (ScriptedSpreadsheetModel if smoke else SpreadsheetModel) if baseline else CredentialSafeLitellmModel
            if smoke:
                extra_model["task_context"] = task_vars
            model = model_class(model_name=resolved["name"],
                model_kwargs=kwargs, api_key=resolved["api_key"],
                cost_tracking="ignore_errors" if smoke else self.resolve_cost_tracking(resolved["base_url"]),
                retry_config=transport["retry"],
                wall_time_limit=self.config["agent"].get("wall_time_limit_seconds", 0), **extra_model)
        if environment is not None:
            env = environment
        elif executor is not None:
            env = ExecutorEnvironment(executor)
        else:
            timeout = self.config["agent"].get("command_timeout_seconds")
            env = LocalEnvironment(cwd=str(workdir), **({"timeout": timeout} if timeout else {}))
        if baseline:
            env = SpreadsheetEnvironment(env,
                max_consecutive_timeouts=model.harness.max_consecutive_execution_timeouts,
                timeout_template=self.config["prompts"]["command_cancelled_timeout_template"],
                tools_enabled=model.harness.tools != "bash_only")
        else:
            env = MiniExecutionEnvironment(env)
        agent_options = dict(self.config["agent"], output_path=output)
        agent_options.pop("command_timeout_seconds", None)  # Applied to the environment, not the upstream loop.
        if step_limit is not None:
            if step_limit < 1:
                raise ValueError("step_limit must be positive")
            agent_options["step_limit"] = step_limit
        agent = agent_class(model, env, **agent_options)
        try:
            result = agent.run(task, **task_vars)
        finally:
            cost_entries = [m["extra"] for m in agent.messages if "cost" in m.get("extra", {})]
            cost_entries += getattr(model, "summary_costs", [])
            cost_available = not smoke and bool(cost_entries) and all(m.get("cost_available", False) for m in cost_entries)
            data = agent.save(output, {"info": {"engineering_smoke": smoke, "cost_estimate_available": cost_available,
                                               "config_sources": self.config_sources}})
        return result, data
