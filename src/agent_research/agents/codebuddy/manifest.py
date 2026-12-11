from agent_research.agents.base import HarnessManifest

VERSION = "2.109.3"
MANIFEST = HarnessManifest(
    name="codebuddy", version=VERSION,
    provides=frozenset({"context.prepare", "transport.request", "budget.ledger", "termination.stop",
                        "parser.actions", "observation.format", "execution.middleware"}),
    sources=tuple(f"src/agent_research/agents/codebuddy/{name}.py" for name in
                  ("__init__", "manifest", "adapter", "worker", "session", "events")),
    native_trajectory="codebuddy.trajectory.json", harbor_agent_name="research-codebuddy",
    display_name="CodeBuddy Code", atif_agent_name="CodeBuddy Code", version_key="codebuddy_version",
    default_agent_config="configs/agents/codebuddy.yaml",
    limits=(
        "Native parallel tool calls within a single model response execute concurrently; "
        "3 consecutive Bash timeouts stop the run after the released batch before the next model request "
        "(after_released_batch), so a later command in the same batch may still run and mutate /workspace.",
    ),
)
