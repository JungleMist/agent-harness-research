"""SWE-agent harness package.

Upstream asserts SWE_AGENT_TRAJECTORY_DIR exists and configures loggers/cost maps at import
time; keep all generated directories and caches inside this project before any sweagent,
swerex, or litellm import.
"""
import os

from agent_research.common.paths import ROOT

_CACHE_DIR = ROOT / ".cache" / "swe-agent"
_TRAJECTORY_DIR = _CACHE_DIR / "trajectories"
_CONFIG_DIR = _CACHE_DIR / "config"
_LOG_DIR = _CACHE_DIR / "logs"

for _directory in (_CACHE_DIR, _TRAJECTORY_DIR, _CONFIG_DIR, _LOG_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("SWE_AGENT_TRAJECTORY_DIR", str(_TRAJECTORY_DIR))
os.environ.setdefault("SWE_AGENT_LOG_DIR", str(_LOG_DIR))
os.environ.setdefault("SWE_AGENT_CACHE_DIR", str(_CACHE_DIR))
os.environ.setdefault("SWE_AGENT_LOG_STREAM_LEVEL", "WARNING")
os.environ.setdefault("SWE_REX_LOG_STREAM_LEVEL", "WARNING")
