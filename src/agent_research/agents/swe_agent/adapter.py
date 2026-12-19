"""SWE-agent harness adapter wiring SWEEnv, ExecutorDeployment, ResearchSweModel, and dual trajectories."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_research.agents.swe_agent.agent import ResearchSweDefaultAgent
from agent_research.agents.swe_agent.manifest import MANIFEST
from agent_research.agents.swe_agent.model import ResearchSweModel, SmokeSweModel
from agent_research.agents.swe_agent.runtime import ExecutorDeployment
from agent_research.agents.swe_agent.trajectory import raw_traj_path, save_dual_trajectories
from agent_research.common.config import compose_config, extension_options
from agent_research.common.execution import DEFAULT_TIMEOUT_TEMPLATE
from agent_research.common.executors import LocalExecutor
from agent_research.common.llm import (
    load_project_env,
    resolve_cost_tracking,
    resolve_model_config,
    resolve_request_config,
    resolve_sampling_config,
    resolve_thinking_config,
)
from agent_research.common.paths import ROOT
from agent_research.common.task_metrics import chat_trajectory_metrics
from sweagent.agent.agents import TemplateConfig
from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.swe_env import SWEEnv
from sweagent.tools.bundle import Bundle
from sweagent.tools.parsing import FunctionCallingParser
from sweagent.tools.tools import ToolConfig, ToolHandler


def _bundle_path(name: str) -> Path:
    return (ROOT / "third_party" / "swe-agent" / "tools" / name).resolve()


def _build_tool_config(
    config: dict[str, Any],
    prompts: dict[str, Any],
    command_timeout: int,
) -> tuple[ToolConfig, dict[str, Any] | None]:
    ssb_tools = extension_options(config, "ssb-tools") is not None
    bundles: list[Bundle] = []
    ssb_tools_info: dict[str, Any] | None = None
    if ssb_tools:
        submit_dir = _bundle_path("submit")
        view_xlsx_dir = _bundle_path("view_xlsx")
        bundles = [Bundle(path=submit_dir), Bundle(path=view_xlsx_dir)]
        ssb_tools_info = {
            "bundles": [str(submit_dir), str(view_xlsx_dir)],
            "view_xlsx_sha256": hashlib.sha256((view_xlsx_dir / "bin" / "view_xlsx").read_bytes()).hexdigest(),
            "submit_sha256": hashlib.sha256((submit_dir / "bin" / "submit").read_bytes()).hexdigest(),
        }
    tool_kwargs: dict[str, Any] = {
        "bundles": bundles,
        "enable_bash_tool": True,
        "parse_function": FunctionCallingParser(),
        "execution_timeout": command_timeout,
        "max_consecutive_execution_timeouts": 3,
    }
    if "format_error_template" in prompts:
        tool_kwargs["format_error_template"] = prompts["format_error_template"]
    return ToolConfig(**tool_kwargs), ssb_tools_info


class SweAgentAdapter:
    manifest = MANIFEST

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        model_config_path: Path | None = None,
        prompt_config_path: Path | None = None,
    ):
        load_project_env(ROOT, load_dotenv)
        self.config, self.config_sources = compose_config(
            config_path or ROOT / MANIFEST.default_agent_config,
            model_config_path,
            prompt_config_path,
        )
        if self.config["harness"]["name"] != MANIFEST.name:
            raise ValueError(
                f"Agent config selects harness {self.config['harness']['name']!r}, not {MANIFEST.name!r}"
            )

    def resolve_model_config(self, model_name: str | None = None) -> dict[str, Any]:
        return resolve_model_config(self.config.get("model"), model_name)

    def resolve_cost_tracking(self, base_url: str | None) -> str:
        return resolve_cost_tracking(self.config.get("model"), base_url)

    def resolve_request_config(self) -> dict[str, Any]:
        return resolve_request_config(self.config.get("model"))

    def discover_tools(self, *, smoke: bool = False) -> list[dict[str, Any]]:
        del smoke
        prompts = dict(self.config.get("prompts", self.config["agent"]))
        command_timeout = self.config["agent"].get("command_timeout_seconds") or 60
        tool_config, _ = _build_tool_config(self.config, prompts, command_timeout)
        return deepcopy(tool_config.tools)

    def metrics(self, data: dict[str, Any]) -> dict[str, Any]:
        return chat_trajectory_metrics(data)

    def run(
        self,
        task: str,
        *,
        workdir: Path,
        output: Path,
        smoke: bool = False,
        model_name: str | None = None,
        executor=None,
        step_limit: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from agent_research.prompts import task_variables

        options = dict(self.config["agent"])
        if step_limit is not None:
            if step_limit < 1:
                raise ValueError("step_limit must be positive")
            options["step_limit"] = step_limit

        context_options = extension_options(self.config, "context_management")
        ssb_tools = extension_options(self.config, "ssb-tools") is not None
        prompts = dict(self.config.get("prompts", options))
        gepa = None
        gepa_options = extension_options(self.config, "gepa_context")
        if gepa_options is not None:
            from agent_research.optimizations.gepa_context.injection import GepaContextRuntime

            gepa = GepaContextRuntime(gepa_options)
            prompts = gepa.templates(prompts)
            options.update({k: prompts[k] for k in ("system_template", "instance_template")})
        skillopt = None
        skillopt_options = extension_options(self.config, "skillopt_context")
        if skillopt_options is not None:
            from agent_research.optimizations.skillopt_context.injection import SkillOptContextRuntime

            skillopt = SkillOptContextRuntime(skillopt_options)
            prompts = skillopt.templates(prompts)
            options.update({k: prompts[k] for k in ("system_template", "instance_template")})

        archive_observations = bool(
            context_options and context_options.get("observation_truncation", {}).get("enabled", False)
        )
        task_vars = task_variables(prompts, task)
        command_timeout = options.get("command_timeout_seconds") or 60

        tool_config, ssb_tools_info = _build_tool_config(self.config, prompts, command_timeout)
        tool_handler = ToolHandler(tool_config)

        max_output_tokens = self.config["model"].get("max_output_tokens")
        max_input_tokens = self.config["model"].get("max_input_tokens")
        sampling_config = resolve_sampling_config(self.config.get("model"))
        if smoke:
            model = SmokeSweModel(
                tools=tool_config,
                task_context=task_vars,
                ssb_tools=ssb_tools,
                max_output_tokens=max_output_tokens,
                max_input_tokens=max_input_tokens,
                sampling_config=sampling_config,
            )
        else:
            resolved = self.resolve_model_config(model_name)
            transport = self.resolve_request_config()
            model_kwargs = {
                "timeout": transport["request_timeout"],
                "num_retries": 0,
                **sampling_config,
                **resolve_thinking_config(self.config.get("model")),
            }
            if resolved["base_url"]:
                model_kwargs["api_base"] = resolved["base_url"]
            model = ResearchSweModel(
                model_name=resolved["name"],
                tools=tool_config,
                model_kwargs=model_kwargs,
                api_key=resolved["api_key"],
                cost_tracking=self.resolve_cost_tracking(resolved["base_url"]),
                retry_config=transport["retry"],
                wall_time_limit=options.get("wall_time_limit_seconds", 0),
                max_output_tokens=max_output_tokens,
                max_input_tokens=max_input_tokens,
                sampling_config=sampling_config,
            )
        if gepa and model.tools.use_function_calling:
            model.tool_schemas = gepa.apply_tools(model.tool_schemas)

        template_kwargs: dict[str, Any] = {
            "system_template": options["system_template"],
            "instance_template": options["instance_template"],
            "command_cancelled_timeout_template": prompts.get(
                "command_cancelled_timeout_template", DEFAULT_TIMEOUT_TEMPLATE
            ),
        }
        for key in (
            "next_step_template",
            "next_step_no_output_template",
            "next_step_truncated_observation_template",
            "max_observation_length",
        ):
            if key in prompts:
                template_kwargs[key] = prompts[key]
        templates = TemplateConfig(**template_kwargs)

        base_executor = executor or LocalExecutor(cwd=workdir, timeout=command_timeout)
        deployment = ExecutorDeployment(
            base_executor,
            workdir=workdir,
            timeout_template=prompts.get("command_cancelled_timeout_template", DEFAULT_TIMEOUT_TEMPLATE),
            archive_observations=archive_observations,
            plain_submission_marker=not ssb_tools,
        )
        # SWEEnv.reset() runs `cd /` when repo=None; restore _SWE_WORKDIR immediately afterward.
        env = SWEEnv(
            deployment=deployment,
            repo=None,
            post_startup_commands=['cd "${_SWE_WORKDIR:-.}"'],
            name="main",
        )
        output = Path(output)
        raw_path = raw_traj_path(output)
        agent = ResearchSweDefaultAgent(
            templates=templates,
            tools=tool_handler,
            model=model,
            step_limit=options.get("step_limit", 0),
            cost_limit=options.get("cost_limit", 0.0),
            wall_time_limit_seconds=options.get("wall_time_limit_seconds", 0),
            max_consecutive_format_errors=options.get("max_consecutive_format_errors", 3),
            context_options=context_options,
            max_input_tokens=max_input_tokens,
            prompts=prompts,
            gepa=gepa,
            skillopt=skillopt,
            extra_template_vars={**base_executor.get_template_vars(), "task": task, **task_vars},
            raw_traj_path=raw_path,
        )
        problem_statement = TextProblemStatement(
            text=task,
            extra_fields={**base_executor.get_template_vars(), "task": task, **task_vars},
        )

        chat_data: dict[str, Any] | None = None
        try:
            env.start()
            agent.run(env, problem_statement, output_dir=output.parent)
        finally:
            try:
                try:
                    runtime_serialized = deployment.runtime.serialize()
                except Exception:
                    runtime_serialized = base_executor.serialize()
                runtime_info = dict(runtime_serialized.get("info", {}) or {})
                execution_info = runtime_info.pop("execution", {})
                env_info = runtime_info
                runtime_obj = getattr(deployment, "_runtime", None)
                if ssb_tools_info is not None and runtime_obj is not None:
                    ssb_tools_info["virtual_root"] = runtime_obj.virtual_root

                cost_entries = [m["extra"] for m in agent.chat_messages if "cost" in m.get("extra", {})]
                cost_entries += agent.summary_costs
                cost_available = (
                    not smoke
                    and bool(cost_entries)
                    and all(entry.get("cost_available", False) for entry in cost_entries)
                )
                _, chat_data = save_dual_trajectories(
                    output=output,
                    agent=agent,
                    model=model,
                    execution_info=execution_info,
                    env_info=env_info,
                    agent_config=options,
                    smoke=smoke,
                    cost_available=cost_available,
                    config_sources=self.config_sources,
                    context_info=agent.context_info(),
                    gepa_info=agent.gepa_info(),
                    skillopt_info=agent.skillopt_info(),
                    ssb_tools_info=ssb_tools_info,
                )
            finally:
                try:
                    env.close()
                except Exception:
                    pass

        assert chat_data is not None
        result = {
            "exit_status": chat_data["info"]["exit_status"],
            "submission": chat_data["info"]["submission"],
        }
        return result, chat_data
