"""Default run directories shared by local and Harbor launchers; no run locks."""
from datetime import datetime
import hashlib
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
TIMEZONE = ZoneInfo("Asia/Shanghai")
OUTPUT_PATTERN = "results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/"
SMOKE_MODEL = "openai/harness-smoke"


def _component(value: str) -> str:
    """One safe, bounded filename component, retaining Unicode letters and digits."""
    name = re.sub(r"[^\w.-]+", "-", str(value)).strip("._-") or "unknown"
    if len(name.encode("utf-8")) > 64:
        name = name.encode("utf-8")[:47].decode("utf-8", errors="ignore") + "-" + hashlib.sha256(str(value).encode()).hexdigest()[:16]
    return name


def agent_label(config_sources: dict) -> str:
    return Path(config_sources["agent"]["path"]).stem


def default_output_directory(dataset: str, agent: str, model: str, *,
                             results_root: Path | None = None, now: datetime | None = None) -> Path:
    moment = now or datetime.now(TIMEZONE)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=TIMEZONE)
    stamp = moment.astimezone(TIMEZONE).strftime("%Y%m%d%H%M")
    name = "_".join((_component(dataset), _component(agent), _component(model), stamp))
    return (Path(results_root) if results_root is not None else ROOT / "results").expanduser().resolve() / name


def create_output_directory(output: Path | None, *, dataset: str, agent: str, model: str) -> Path:
    """Reserve an automatic directory; explicit paths keep each launcher's old semantics."""
    directory = Path(output).expanduser().resolve() if output is not None else default_output_directory(dataset, agent, model)
    try:
        directory.mkdir(parents=True, exist_ok=output is not None)
    except FileExistsError:
        raise FileExistsError(f"Default output already exists: {directory}; specify --output to select a different run directory") from None
    return directory
