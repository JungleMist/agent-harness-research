"""Environment config handed to Harbor, which manages the environment itself.

Harbor fields pass through unchanged; optional setup.documentation is project-owned:
Harbor creates, runs, collects artifacts from, retries and deletes the environment.
Launchers supply only what to run (agents, tasks, job name and directory). This is the
only module that builds a JobConfig.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil

import yaml
from harbor.models.job.config import JobConfig, RetryConfig
from harbor.models.task.config import ArtifactConfig
from harbor.models.trial.config import EnvironmentConfig

from agent_research.common.paths import ROOT
from agent_research.benchmarks.harbor_setup import validate_setup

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
    """Validate Harbor fields and resolve the optional documentation source relative to this file."""
    path = Path(path or DEFAULT_ENVIRONMENT_CONFIG).expanduser().resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "environment" not in data:
        raise ValueError(f"{path}: environment config requires an environment mapping (Harbor EnvironmentConfig)")
    reserved = sorted(set(data) & LAUNCHER_KEYS)
    if reserved:
        raise ValueError(f"{path}: {', '.join(reserved)} are chosen by the launcher, not the environment config")
    unknown = sorted(set(data) - ENVIRONMENT_KEYS - {"setup"})
    if unknown:
        raise ValueError(f"{path}: unsupported keys {', '.join(unknown)}; allowed: {', '.join(sorted(ENVIRONMENT_KEYS | {'setup'}))}")
    if "setup" in data:
        data["setup"] = validate_setup(data["setup"], path.parent)
    try:
        JobConfig.model_validate({key: deepcopy(value) for key, value in data.items() if key != "setup"})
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
    config = deepcopy(environment_config)
    setup = config.pop("setup", None)
    job = JobConfig.model_validate({**config, "job_name": job_name,
                                   "jobs_dir": jobs_dir, "agents": deepcopy(agents), "tasks": tasks, "quiet": quiet})
    if setup is not None:
        for agent in job.agents:
            if "environment_setup" in agent.kwargs:
                raise ValueError("environment_setup is owned by the environment config")
            agent.kwargs = {**agent.kwargs, "environment_setup": deepcopy(setup)}
    return job


def require_single_attempt(environment_config: dict) -> None:
    """Dataset summaries have one result per task; reject unsupported repeats before dispatch."""
    if environment_config.get("n_attempts", 1) != 1:
        raise ValueError("Dataset batch runners require n_attempts=1; use separate runs or the single-task entry point for repeated attempts")


def describe(environment_config: dict) -> dict:
    """Effective Harbor values of the environment keys, for provenance and dry runs."""
    dumped = JobConfig.model_validate({k: deepcopy(v) for k, v in environment_config.items() if k != "setup"}).model_dump(mode="json")
    result = {key: dumped[key] for key in sorted(ENVIRONMENT_KEYS)}
    if "setup" in environment_config:
        result["setup"] = deepcopy(environment_config["setup"])
    return result


def save_environment_snapshot(environment_config: dict, output) -> Path:
    path = Path(output) / "config_snapshot" / "environment.yaml"
    config = deepcopy(environment_config)
    doc = config.get("setup", {}).get("documentation", {})
    if doc.get("enabled"):
        destination = path.parent / "documentation"
        shutil.copytree(doc["source"], destination)
        doc["source"] = str(destination.resolve())
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return path
