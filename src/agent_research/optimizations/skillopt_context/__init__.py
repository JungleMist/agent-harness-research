"""Harbor bridge and runtime injection for SkillOpt context optimization."""

from .injection import SkillOptContextRuntime
from .manifest import MANIFEST, SkillOptContextConfig

__all__ = ["MANIFEST", "SkillOptContextConfig", "SkillOptContextRuntime"]
