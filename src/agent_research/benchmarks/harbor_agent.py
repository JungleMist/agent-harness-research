"""Run a registered harness loop on the host with all tool execution routed through Harbor.

Benchmark code knows only the registry and contract types. Every harness saves a native
chat trajectory; this module derives ATIF and agent/metrics.json from it. ATIF observation
results are enriched with native execution metadata (common/atif.py); a failed run keeps a
partial ATIF next to its partial native trajectory.
"""

import asyncio
import json
from pathlib import Path

from agent_research.agents.base import GRADABLE_EXIT_STATUSES
from agent_research.agents.registry import harness_manifest, load_adapter
from agent_research.benchmarks.harbor_executor import HarborExecutor
from agent_research.benchmarks.harbor_setup import inject_documentation, validate_setup
from agent_research.common.atif import enrich_observations
from agent_research.common.composition import check_composition
from agent_research.common.paths import ROOT
from agent_research.common.task_metrics import chat_trajectory_metrics, write_metrics
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.mini_swe_agent import convert_mini_swe_agent_to_atif as chat_to_atif
from harbor.models.agent.context import AgentContext


def write_partial_metrics(native: Path, logs_dir: Path) -> None:
    """A failed run keeps its saved trajectory; record what it measured."""
    try:
        write_metrics(logs_dir, chat_trajectory_metrics(json.loads(native.read_text())))
    except (OSError, ValueError, TypeError, AttributeError):
        pass


def atif_json(atif, messages) -> str:
    payload = json.loads(atif.model_dump_json())
    enrich_observations(payload, messages)
    return json.dumps(payload, ensure_ascii=False, indent=2)


def write_partial_atif(native: Path, logs_dir: Path, session_id: str, manifest) -> None:
    """Best effort: never mask the original failure."""
    try:
        data = json.loads(native.read_text())
        atif = chat_to_atif(data, session_id)
        atif.agent.name = manifest.atif_agent_name
        atif.agent.version = manifest.version
        atif.notes = (atif.notes or "") + "; partial trajectory of a failed agent run."
        (logs_dir / "trajectory.json").write_text(atif_json(atif, data.get("messages") or []))
    except Exception:
        pass


class ResearchHarborAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)
    HARNESS = None

    def __init__(self, *args, smoke=False, config_path=None, model_config_path=None, prompt_config_path=None,
                 environment_setup=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(smoke, bool):
            raise ValueError("smoke must be a boolean")
        self.smoke = smoke
        self.environment_setup = validate_setup({} if environment_setup is None else environment_setup, ROOT)
        self.documentation_metadata = {}
        manifest = harness_manifest(self.HARNESS)
        self.adapter = load_adapter(Path(config_path) if config_path else ROOT / manifest.default_agent_config,
                                    model_config=Path(model_config_path) if model_config_path else None,
                                    prompt_config=Path(prompt_config_path) if prompt_config_path else None)
        if self.adapter.manifest.name != self.HARNESS:
            raise ValueError(f"Agent config selects harness {self.adapter.manifest.name!r}; "
                             f"{type(self).__name__} runs {self.HARNESS!r}")

    def version(self):
        return self.adapter.manifest.version

    async def setup(self, environment):
        result = await environment.exec("test -d /workspace", timeout_sec=10)
        if result.return_code != 0:
            raise RuntimeError("Task image must provide /workspace")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        hint, self.documentation_metadata = await inject_documentation(
            environment, self.environment_setup, self.logs_dir)
        if hint:
            self.adapter.config["agent"]["system_template"] += hint
            if "prompts" in self.adapter.config and "system_template" in self.adapter.config["prompts"]:
                self.adapter.config["prompts"]["system_template"] += hint
        if hasattr(self.adapter, "setup_harbor"):
            await self.adapter.setup_harbor(environment)

    async def run(self, instruction, environment, context: AgentContext):
        manifest = self.adapter.manifest
        executor = HarborExecutor(environment, asyncio.get_running_loop(),
                                  timeout=self.adapter.config["agent"].get("command_timeout_seconds") or 15)
        native = self.logs_dir / manifest.native_trajectory
        try:
            result, data = await asyncio.to_thread(
                self.adapter.run, instruction, workdir=Path("/workspace"), output=native,
                smoke=self.smoke, model_name=self.model_name, executor=executor)
        except BaseException:
            write_partial_metrics(native, self.logs_dir)
            write_partial_atif(native, self.logs_dir, self.session_id or self.name(), manifest)
            raise
        finally:
            executor.cancel()
        atif = chat_to_atif(data, self.session_id or self.name())
        atif.agent.name = manifest.atif_agent_name
        atif.agent.version = manifest.version
        context.cost_usd = data["info"]["model_stats"]["instance_cost"]
        baseline = data["info"].get("baseline", {})
        context_management = data["info"].get("context_management", {})
        summaries = context_management.get("summary_usage", baseline.get("summary_usage", []))
        metrics = chat_trajectory_metrics(data)
        write_metrics(self.logs_dir, metrics)
        context.n_input_tokens = metrics["input_tokens"]
        context.n_output_tokens = metrics["output_tokens"]
        context.n_cache_tokens = metrics["cache_tokens"]
        if atif.final_metrics is not None:
            atif.final_metrics.total_prompt_tokens = context.n_input_tokens
            atif.final_metrics.total_completion_tokens = context.n_output_tokens
            atif.final_metrics.total_cached_tokens = context.n_cache_tokens
        recorded_extensions = {key: data["info"][key] for key in ("context_management", "ssb-tools", "baseline", "gepa_context", "skillopt_context")
                               if key in data["info"]}
        if recorded_extensions:
            atif.extra = {**(atif.extra or {}), **recorded_extensions}
        if context_management or baseline:
            if atif.final_metrics is not None:
                atif.final_metrics.total_cost_usd = context.cost_usd
                atif.final_metrics.extra = {**(atif.final_metrics.extra or {}), "summary_calls": len(summaries)}
            atif.notes = (atif.notes or "") + "; totals include tool-free context summary requests (not action steps)."
        (self.logs_dir / "trajectory.json").write_text(atif_json(atif, data["messages"]))
        context.metadata = {"exit_status": result.get("exit_status"), "engineering_smoke": self.smoke,
                            manifest.version_key: self.version(), "task_metrics": metrics,
                            "cost_estimate_available": data["info"].get("cost_estimate_available", False),
                            "composition": check_composition(self.adapter.config),
                            **({"documentation": self.documentation_metadata} if self.documentation_metadata else {}),
                            **({"summary_calls": len(summaries)} if context_management or baseline else {}),
                            **({"harness": baseline.get("name")} if baseline else {})}
        if result.get("exit_status") not in GRADABLE_EXIT_STATUSES:
            raise RuntimeError(f"{manifest.display_name} exited with {result.get('exit_status')}")


class ResearchMiniSweAgent(ResearchHarborAgent):
    HARNESS = "mini_swe"

    @staticmethod
    def name():
        return "research-mini-swe"


class ResearchMicroAgent(ResearchHarborAgent):
    HARNESS = "micro"

    @staticmethod
    def name():
        return "research-micro"


class ResearchSweAgent(ResearchHarborAgent):
    HARNESS = "swe_agent"

    @staticmethod
    def name():
        return "research-swe-agent"


class ResearchCodeBuddyAgent(ResearchHarborAgent):
    HARNESS = "codebuddy"

    @staticmethod
    def name():
        return "research-codebuddy"
