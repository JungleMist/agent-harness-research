"""Task-visible post-save checking and one-repair workflow support."""

from agent_research.optimizations.base import ModuleManifest

NAME = "post_submission_repair"


def validate_options(options: dict) -> None:
    if set(options) != {"name"}:
        raise ValueError("post_submission_repair takes no options")


MANIFEST = ModuleManifest(
    name=NAME,
    requires=frozenset({"execution.middleware", "termination.stop"}),
    layer="semantic",
    validate_options=validate_options,
    sources=(
        "src/agent_research/optimizations/post_submission_repair/checker.py",
        "src/agent_research/resources/atomic_workbook_checker.py",
        "src/agent_research/agents/mini_swe/environment.py",
        "src/agent_research/agents/mini_swe/extensions.py",
    ),
)
