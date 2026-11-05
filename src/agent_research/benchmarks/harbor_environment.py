"""Environment config handed to Harbor, which manages the environment itself.

An environment config file is a subset of Harbor's JobConfig, passed through unchanged:
Harbor creates, runs, collects artifacts from, retries and deletes the environment.
Launchers supply only what to run (agents, tasks, job name and directory). This is the
only module that builds a JobConfig.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig, RetryConfig
from harbor.models.task.config import ArtifactConfig
from harbor.models.trial.config import EnvironmentConfig

from agent_research.common.paths import ROOT

DEFAULT_ENVIRONMENT_CONFIG = ROOT / "configs/environments/harbor_docker.yaml"
SMOKE_ENVIRONMENT_CONFIG = ROOT / "configs/environments/harbor_docker_smoke.yaml"
ENVIRONMENT_KEYS = frozenset({
    "environment", "artifacts", "retry", "n_attempts", "n_concurrent_trials", "timeout_multiplier",
    "agent_timeout_multiplier", "verifier_timeout_multiplier", "agent_setup_timeout_multiplier",
    "environment_build_timeout_multiplier",
})
# What to run is chosen by the launcher, never by an environment file.
LAUNCHER_KEYS = frozenset({"agents", "tasks", "datasets", "jobs_dir", "job_name", "quiet", "source_jobs"})


def load_environment_config(path=None) -> tuple[dict, dict]:
    """Return (config, source); Harbor's own models validate every value."""
    path = Path(path or DEFAULT_ENVIRONMENT_CONFIG).expanduser().resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "environment" not in data:
        raise ValueError(f"{path}: environment config requires an environment mapping (Harbor EnvironmentConfig)")
    reserved = sorted(set(data) & LAUNCHER_KEYS)
    if reserved:
        raise ValueError(f"{path}: {', '.join(reserved)} are chosen by the launcher, not the environment config")
    unknown = sorted(set(data) - ENVIRONMENT_KEYS)
    if unknown:
        raise ValueError(f"{path}: unsupported keys {', '.join(unknown)}; allowed: {', '.join(sorted(ENVIRONMENT_KEYS))}")
    try:
        JobConfig.model_validate(deepcopy(data))
    except ValueError as error:
        raise ValueError(f"{path}: invalid Harbor environment config: {error}") from None
    misspelled = _unknown_fields(data)
    if misspelled:
        # Harbor ignores unknown fields; validate shapes first, then reject misspellings.
        raise ValueError(f"{path}: unknown Harbor fields {', '.join(misspelled)}")
    source = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return data, source


def _unknown_fields(data: dict) -> list[str]:
    """Nested keys that are not fields of Harbor's own models (checked against Harbor, not copied)."""
    models = {"environment": EnvironmentConfig, "retry": RetryConfig}
    unknown = []
    for key, model in models.items():
        if isinstance(data.get(key), dict):
            unknown += [f"{key}.{name}" for name in data[key] if name not in model.model_fields]
    for index, item in enumerate(data.get("artifacts") or []):
        if isinstance(item, dict):
            unknown += [f"artifacts[{index}].{name}" for name in item if name not in ArtifactConfig.model_fields]
    return unknown


def job_config(environment_config: dict, *, job_name, jobs_dir, agents, tasks, quiet=True) -> JobConfig:
    return JobConfig.model_validate({**deepcopy(environment_config), "job_name": job_name,
                                     "jobs_dir": jobs_dir, "agents": agents, "tasks": tasks, "quiet": quiet})


def require_single_attempt(environment_config: dict) -> None:
    """Dataset summaries have one result per task; reject unsupported repeats before dispatch."""
    if environment_config.get("n_attempts", 1) != 1:
        raise ValueError("Dataset batch runners require n_attempts=1; use separate runs or the single-task entry point for repeated attempts")


def describe(environment_config: dict) -> dict:
    """Effective Harbor values of the environment keys, for provenance and dry runs."""
    dumped = JobConfig.model_validate(deepcopy(environment_config)).model_dump(mode="json")
    return {key: dumped[key] for key in sorted(ENVIRONMENT_KEYS)}


def save_environment_snapshot(environment_config: dict, output) -> Path:
    path = Path(output) / "config_snapshot" / "environment.yaml"
    path.write_text(yaml.safe_dump(environment_config, allow_unicode=True, sort_keys=False))
    return path
