"""micro capabilities: every socket, including loop control (it owns its loop)."""
from agent_research.agents.base import CAPABILITIES, HarnessManifest

MANIFEST = HarnessManifest(
    name="micro",
    version="0.1.0",
    provides=CAPABILITIES,
    sources=("src/agent_research/agents/micro/manifest.py",
             "src/agent_research/agents/micro/loop.py",
             "src/agent_research/agents/micro/sockets.py",
             "src/agent_research/agents/micro/adapter.py",
             "src/agent_research/common/llm.py",
             "src/agent_research/common/executors.py"),
    native_trajectory="micro.trajectory.json",
    harbor_agent_name="research-micro",
    display_name="micro harness",
    atif_agent_name="micro",
    version_key="micro_version",
    default_agent_config="configs/agents/micro.yaml",
    limits=("the loop is query -> parse -> execute -> observe -> check; features are sockets, not loop code",),
)
