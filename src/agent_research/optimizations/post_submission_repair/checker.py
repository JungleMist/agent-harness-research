"""Host bridge to the exact standalone checker installed in Harbor containers."""

import importlib.util
from pathlib import Path
import sys

from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()

RESOURCE = Path(__file__).resolve().parents[2] / "resources/atomic_workbook_checker.py"
SPEC = importlib.util.spec_from_file_location("agent_research_atomic_workbook_checker", RESOURCE)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load {RESOURCE}")
_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = _MODULE
SPEC.loader.exec_module(_MODULE)

# Re-export the same functions and constants; offline verification therefore
# exercises the file later executed by the container, not a parallel implementation.
globals().update({name: value for name, value in vars(_MODULE).items() if not name.startswith("__")})
