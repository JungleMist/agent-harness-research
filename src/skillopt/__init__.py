"""Clean-room Python stdlib implementation of Microsoft SkillOpt text-space skill optimization.

Algorithmic provenance: inspired by Microsoft Research's ``microsoft/SkillOpt``
("SkillOpt: Executive Strategy for Self-Evolving Agent Skills", MIT License),
adapted to Harbor's injected Evaluator and ChatClient protocols for factorial
harness optimization studies.
"""

from .aggregate import aggregate_patches
from .reflect import SkillReflector, partition_rollouts
from .schedule import compute_learning_rate
from .skill import (
    ParsedSkill,
    apply_atomic_patches,
    compose_skill_regions,
    normalize_skill_markdown,
    parse_skill_regions,
    update_appendix_region,
    update_slow_region,
    validate_skill_markdown,
)
from .slow_update import SlowUpdater
from .trainer import BudgetReached, EvalCache, SkillOptTrainer, aggregate_scores, read, save
from .types import (
    APPENDIX_END,
    APPENDIX_START,
    DEFAULT_FORBIDDEN_MARKERS,
    DEFAULT_MAX_APPENDIX_CHARS,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_SLOW_CHARS,
    PATCH_OPS,
    PROTECTED_MARKERS,
    SLOW_END,
    SLOW_START,
    AtomicPatch,
    ChatClient,
    EvalScore,
    Evaluator,
    RejectedEdit,
    SkillCandidate,
    SkillSpec,
    TaskRollout,
    digest,
)

__all__ = [
    "APPENDIX_END",
    "APPENDIX_START",
    "AtomicPatch",
    "BudgetReached",
    "ChatClient",
    "DEFAULT_FORBIDDEN_MARKERS",
    "DEFAULT_MAX_APPENDIX_CHARS",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_SLOW_CHARS",
    "EvalCache",
    "EvalScore",
    "Evaluator",
    "PATCH_OPS",
    "PROTECTED_MARKERS",
    "ParsedSkill",
    "RejectedEdit",
    "SLOW_END",
    "SLOW_START",
    "SkillCandidate",
    "SkillOptTrainer",
    "SkillReflector",
    "SkillSpec",
    "SlowUpdater",
    "TaskRollout",
    "aggregate_patches",
    "aggregate_scores",
    "apply_atomic_patches",
    "compose_skill_regions",
    "compute_learning_rate",
    "digest",
    "normalize_skill_markdown",
    "parse_skill_regions",
    "partition_rollouts",
    "read",
    "save",
    "update_appendix_region",
    "update_slow_region",
    "validate_skill_markdown",
]
