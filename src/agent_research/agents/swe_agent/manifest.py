"""swe_agent capabilities; importable without importing heavy upstream runtime modules."""
from importlib.metadata import version

from agent_research.agents.base import CAPABILITIES, HarnessManifest

MANIFEST = HarnessManifest(
    name="swe_agent",
    version=version("sweagent"),
    provides=CAPABILITIES - {"loop.control"},
    sources=(
        "src/agent_research/agents/swe_agent/__init__.py",
        "src/agent_research/agents/swe_agent/manifest.py",
        "src/agent_research/agents/swe_agent/runtime.py",
        "src/agent_research/agents/swe_agent/model.py",
        "src/agent_research/agents/swe_agent/agent.py",
        "src/agent_research/agents/swe_agent/trajectory.py",
        "src/agent_research/agents/swe_agent/adapter.py",
    ),
    native_trajectory="swe-agent.trajectory.json",
    harbor_agent_name="research-swe-agent",
    display_name="SWE-agent",
    atif_agent_name="swe-agent",
    version_key="swe_agent_version",
    default_agent_config="configs/agents/swe_agent.yaml",
    limits=(
        "upstream DefaultAgent.run() owns the loop, exception dispatch, and step bookkeeping",
        "commands execute in a persistent bash session bridged over a neutral Executor",
        "writes native SWE-agent .traj alongside the OpenAI-chat swe-agent.trajectory.json",
    ),
)
