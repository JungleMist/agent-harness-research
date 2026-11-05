"""micro adapter: compose sockets from the selected config and run the micro loop."""
from pathlib import Path

from dotenv import load_dotenv

from agent_research.agents.micro.loop import Budget, MicroLoop
from agent_research.agents.micro.manifest import MANIFEST
from agent_research.agents.micro.smoke import SMOKE_MODEL, ScriptedChat
from agent_research.agents.micro.sockets import (PLAIN_BASH_TOOL, NoContext, PlainObserver, PlainParser,
                                                 SpreadsheetContext, SpreadsheetObserver, SpreadsheetParser,
                                                 SubmissionMarker, Transport)
from agent_research.common.config import compose_config, extension_options
from agent_research.common.execution import ExecutionEnvironment
from agent_research.common.executors import LocalExecutor
from agent_research.common.llm import (ChatTransport, load_project_env, resolve_cost_tracking,
                                       resolve_model_config, resolve_request_config, resolve_sampling_config)
from agent_research.common.paths import ROOT
from agent_research.common.task_metrics import chat_trajectory_metrics

LOOP_OPTIONS = {"command_timeout_seconds", "step_limit", "cost_limit", "wall_time_limit_seconds", "max_consecutive_format_errors",
                "system_template", "instance_template"}


class MicroAdapter:
    manifest = MANIFEST

    def __init__(self, config_path: Path | None = None, *,
                 model_config_path: Path | None = None, prompt_config_path: Path | None = None):
        load_project_env(ROOT, load_dotenv)
        self.config, self.config_sources = compose_config(config_path or ROOT / MANIFEST.default_agent_config,
                                                          model_config_path, prompt_config_path)
        if self.config["harness"]["name"] != MANIFEST.name:
            raise ValueError(f"Agent config selects harness {self.config['harness']['name']!r}, not {MANIFEST.name!r}")
        unknown = set(self.config["agent"]) - LOOP_OPTIONS
        if unknown:
            raise ValueError(f"micro agent options: {sorted(LOOP_OPTIONS)}; unknown {sorted(unknown)}")

    def resolve_model_config(self, model_name=None):
        return resolve_model_config(self.config.get("model"), model_name)

    def resolve_cost_tracking(self, base_url):
        return resolve_cost_tracking(self.config.get("model"), base_url)

    def resolve_request_config(self):
        return resolve_request_config(self.config.get("model"))

    def metrics(self, data):
        return chat_trajectory_metrics(data)

    def _chat(self, model_name, max_output_tokens=None):
        resolved = self.resolve_model_config(model_name)
        transport = self.resolve_request_config()
        kwargs = {"timeout": transport["request_timeout"], "num_retries": 0,
                  **resolve_sampling_config(self.config.get("model"))}
        if resolved["base_url"]:
            kwargs["api_base"] = resolved["base_url"]
        # Plain profiles read the declared cap from the model config; SWE passes its validated value.
        if max_output_tokens is None:
            max_output_tokens = self.config["model"].get("max_output_tokens")
        return ChatTransport(model_name=resolved["name"], model_kwargs=kwargs, api_key=resolved["api_key"],
                             cost_tracking=self.resolve_cost_tracking(resolved["base_url"]), retry_config=transport["retry"],
                             wall_time_limit=self.config["agent"].get("wall_time_limit_seconds", 0),
                             max_output_tokens=max_output_tokens)

    def run(self, task: str, *, workdir: Path, output: Path, smoke: bool = False,
            model_name: str | None = None, executor=None, step_limit: int | None = None):
        options = dict(self.config["agent"])
        if step_limit is not None:
            if step_limit < 1:
                raise ValueError("step_limit must be positive")
            options["step_limit"] = step_limit
        spreadsheet = extension_options(self.config, "spreadsheetbench_swe")
        budget = Budget(options.get("step_limit", 0), options.get("cost_limit", 0.0),
                        options.get("wall_time_limit_seconds", 0), exit_reasons=spreadsheet is not None)
        timeout = self.config["agent"].get("command_timeout_seconds")
        base = executor or LocalExecutor(cwd=workdir, **({"timeout": timeout} if timeout else {}))
        task_vars = {}
        if spreadsheet is not None:
            from agent_research.optimizations.spreadsheetbench import SpreadsheetHarnessConfig
            from agent_research.prompts.spreadsheetbench import task_context
            from agent_research.tools.spreadsheet import SpreadsheetExecution, tool_schemas
            settings = SpreadsheetHarnessConfig.model_validate(spreadsheet)
            prompts = self.config.get("prompts", {})
            limits = {name: self.config["model"].get(name) for name in ("max_input_tokens", "max_output_tokens")}
            for name, value in limits.items():
                if type(value) is not int or value <= (2 if name == "max_input_tokens" else 0):
                    raise ValueError(f"Spreadsheet baseline requires model.{name} in the selected model YAML")
            task_vars = task_context(task)
            tools = tool_schemas(settings.tools)
            chat = (ScriptedChat.spreadsheet(task_vars, settings.tools) if smoke
                    else self._chat(model_name, limits["max_output_tokens"]))
            transport = Transport(chat, tools)
            context = SpreadsheetContext(settings, prompts, transport, budget, limits["max_input_tokens"])
            parser = SpreadsheetParser(tools, prompts.get("format_error_template"))
            observer = SpreadsheetObserver(prompts)
            env = SpreadsheetExecution(base, timeout_template=prompts["command_cancelled_timeout_template"],
                                       tools_enabled=settings.tools != "bash_only")
        else:
            transport = Transport(ScriptedChat() if smoke else self._chat(model_name), [PLAIN_BASH_TOOL])
            context, parser, observer = NoContext(), PlainParser(), PlainObserver()
            env = ExecutionEnvironment(base)
        loop = MicroLoop(transport=transport, executor=env, parser=parser, observer=observer, context=context,
                         terminations=[SubmissionMarker()], budget=budget,
                         system_template=options["system_template"], instance_template=options["instance_template"],
                         max_consecutive_format_errors=options.get("max_consecutive_format_errors", 3),
                         output_path=output,
                         extra_info={"micro_version": MANIFEST.version, "engineering_smoke": smoke,
                                     "config_sources": self.config_sources,
                                     "config": {"agent": options, "agent_type": "agent_research.agents.micro.loop.MicroLoop"}})
        try:
            result = loop.run(task, **task_vars)
        finally:
            costs = [m["extra"] for m in loop.messages if "cost" in m.get("extra", {})]
            costs += getattr(context, "summary_usage", [])
            loop.extra_info["cost_estimate_available"] = (not smoke and bool(costs)
                                                         and all(c.get("cost_available", False) for c in costs))
            data = loop.save()
        return result, data
