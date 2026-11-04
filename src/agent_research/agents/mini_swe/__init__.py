"""mini-SWE-agent harness package.

Upstream creates config/cache at import time; keep them inside this project. This runs
before any module of this package imports minisweagent or litellm.
"""
import os

from agent_research.common.paths import ROOT

os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(ROOT / ".cache/mini-swe-agent"))
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
