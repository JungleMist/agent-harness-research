"""mini_swe capabilities; importable without importing the upstream package."""
from importlib.metadata import version

from agent_research.agents.base import CAPABILITIES, HarnessManifest

MANIFEST = HarnessManifest(
    name="mini_swe",
    version=version("mini-swe-agent"),
    # Subclasses may override every DefaultAgent hook except run(); see limits.
    provides=CAPABILITIES - {"loop.control"},
    sources=("src/agent_research/agents/mini_swe/__init__.py",
             "src/agent_research/agents/mini_swe/manifest.py",
             "src/agent_research/agents/mini_swe/adapter.py",
             "src/agent_research/agents/mini_swe/environment.py",
             "src/agent_research/agents/mini_swe/extensions.py",
             "src/agent_research/agents/mini_swe/spreadsheet_tools.py"),
    native_trajectory="mini-swe-agent.trajectory.json",
    harbor_agent_name="research-mini-swe",
    display_name="mini-SWE-agent",
    atif_agent_name="mini-swe-agent",
    version_key="mini_swe_agent_version",
    default_agent_config="configs/agents/mini_swe.yaml",
    limits=("upstream DefaultAgent.run() owns the loop, exception dispatch and exit detection",
            "termination only through upstream InterruptAgentFlow subclasses",
            "messages are OpenAI-chat dicts and the full trajectory is saved after every step"),
)
