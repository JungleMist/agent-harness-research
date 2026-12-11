"""Harness and extension registry: import strings only, loaded lazily.

Benchmark dispatch and launchers select a harness through this table, so importing
it never triggers a harness package's import-time configuration.
"""
from importlib import import_module

DEFAULT_HARNESS = "mini_swe"
HARNESSES = {
    "codebuddy": {
        "manifest": "agent_research.agents.codebuddy.manifest:MANIFEST",
        "adapter": "agent_research.agents.codebuddy.adapter:CodeBuddyAdapter",
        "harbor_agent": "agent_research.benchmarks.harbor_agent:ResearchCodeBuddyAgent",
    },
    "mini_swe": {
        "manifest": "agent_research.agents.mini_swe.manifest:MANIFEST",
        "adapter": "agent_research.agents.mini_swe.adapter:MiniSweAdapter",
        "harbor_agent": "agent_research.benchmarks.harbor_agent:ResearchMiniSweAgent",
    },
    "micro": {
        "manifest": "agent_research.agents.micro.manifest:MANIFEST",
        "adapter": "agent_research.agents.micro.adapter:MicroAdapter",
        "harbor_agent": "agent_research.benchmarks.harbor_agent:ResearchMicroAgent",
    },
    "swe_agent": {
        "manifest": "agent_research.agents.swe_agent.manifest:MANIFEST",
        "adapter": "agent_research.agents.swe_agent.adapter:SweAgentAdapter",
        "harbor_agent": "agent_research.benchmarks.harbor_agent:ResearchSweAgent",
    },
}
EXTENSIONS = {
    "gepa_context": "agent_research.optimizations.gepa_context.manifest:MANIFEST",
    "skillopt_context": "agent_research.optimizations.skillopt_context.manifest:MANIFEST",
    "context_management": "agent_research.optimizations.context_management:MANIFEST",
    "post_submission_repair": "agent_research.optimizations.post_submission_repair:MANIFEST",
    "ssb-tools": "agent_research.tools.spreadsheet:MANIFEST",
}


def _load(path: str):
    module, name = path.split(":")
    return getattr(import_module(module), name)


def _entry(name: str) -> dict:
    if name not in HARNESSES:
        raise ValueError(f"Unknown harness {name!r}; registered: {', '.join(sorted(HARNESSES))}")
    return HARNESSES[name]


def harness_manifest(name: str):
    return _load(_entry(name)["manifest"])


def extension_manifest(name: str):
    if name not in EXTENSIONS:
        raise ValueError(f"Unknown extension {name!r}; registered: {', '.join(sorted(EXTENSIONS))}")
    return _load(EXTENSIONS[name])


def adapter_class(name: str):
    return _load(_entry(name)["adapter"])


def harbor_agent_import_path(name: str) -> str:
    return _entry(name)["harbor_agent"]


def load_adapter(agent_config=None, *, model_config=None, prompt_config=None):
    """Compose the selected profiles, then build the adapter of the selected harness."""
    from agent_research.common.config import DEFAULT_AGENT_CONFIG, compose_config
    path = agent_config or DEFAULT_AGENT_CONFIG
    config, _ = compose_config(path, model_config, prompt_config)
    return adapter_class(config["harness"]["name"])(
        path, model_config_path=model_config, prompt_config_path=prompt_config)
