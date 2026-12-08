"""Contract, composition, 3-harness parity, and CLI tests for SkillOpt."""

import json
from types import SimpleNamespace

import pytest
import yaml
from jinja2 import Template

from agent_research.common.config import compose_config, extension_options
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.splits import split_dataset
from agent_research.optimizations.skillopt_context.audit import baseline_admission, run_skill_canary_check
from agent_research.optimizations.skillopt_context.injection import SkillOptContextRuntime
from agent_research.optimizations.skillopt_context.manifest import (
    SEED_PROMPT_PATHS,
    load_seed_skill,
    seed_prompt_path,
)
from agent_research.optimizations.skillopt_context.runner import apply_skill, load_skill_artifact
from agent_research.prompts import load_prompts
from skillopt import EvalScore, SkillCandidate, normalize_skill_markdown
from test_module_parity import TASK, ScriptedExecutor, patch_swe_scripted_runtime, run


def test_seed_presets_skeletons_and_canary_compaction():
    skeletons = {}
    skills = {}
    hashes = set()
    for preset in ("weak", "standard", "strong"):
        path = seed_prompt_path(preset)
        assert path == (ROOT / SEED_PROMPT_PATHS[preset]).resolve()
        skeletons[preset] = load_prompts(path)
        md = load_seed_skill(preset)
        skills[preset] = md
        hashes.add(SkillCandidate("s0", md).sha256)
        assert len(md) <= 8400
        for placement in ("system", "instance"):
            canary = run_skill_canary_check(skeletons[preset], placement, md)
            assert len(canary["changed_calls"]) == len(canary["exposure_log"]) >= 7
            assert all(row["exposed"] and row["surviving_ratio"] == 1.0 for row in canary["exposure_log"])

    assert skeletons["weak"] == skeletons["standard"] == skeletons["strong"]
    assert len(hashes) == 3
    assert len(skills["weak"]) < len(skills["standard"]) < len(skills["strong"])
    assert "Task Protocol" in skills["standard"]
    assert "libreoffice" in skills["strong"]


def test_literal_jinja_rendering_and_mutual_exclusivity(tmp_path):
    weird_md = normalize_skill_markdown("# Skill\n- Use literal {{instruction}} and {% raw %} safely.")
    rt = SkillOptContextRuntime({"skill_markdown": weird_md, "placement": "system"})
    prompts = rt.templates(load_prompts(ROOT / "configs/prompts/skillopt_swe.yaml"))
    rendered = Template(prompts["system_template"]).render(instruction="unexpected")
    assert "{{instruction}}" in rendered and "{% raw %}" in rendered

    both = tmp_path / "both.yaml"
    base = yaml.safe_load((ROOT / "configs/agents/skillopt_swe.yaml").read_text())
    base["extensions"].insert(0, {"name": "gepa_context"})
    both.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="cannot be enabled together"):
        compose_config(both)

    with pytest.raises(ValueError, match="skillopt_context"):
        compose_config(ROOT / "configs/agents/mini_swe_harbor.yaml", prompt_config=seed_prompt_path("standard"))

    # Also test applying an external best_skill.md artifact.
    best_md = tmp_path / "best_skill.md"
    best_md.write_text("# Deployed Skill\n- Always verify Output formulas.\n")
    cfg, _ = compose_config(ROOT / "configs/agents/skillopt_swe.yaml")
    meta = apply_skill(cfg, best_md)
    assert meta["origin"] == "markdown_file"
    assert "# Deployed Skill" in extension_options(cfg, "skillopt_context")["skill_markdown"]
    assert load_skill_artifact(best_md).sha256 == meta["sha256"]


@pytest.mark.parametrize(
    "agent_profile",
    [
        "configs/agents/skillopt_swe.yaml",
        "configs/agents/skillopt_micro_swe.yaml",
        "configs/agents/skillopt_swe_agent_ssb.yaml",
    ],
)
def test_skillopt_runs_across_all_three_harnesses(tmp_path, monkeypatch, agent_profile):
    if "swe_agent" in agent_profile:
        patch_swe_scripted_runtime(monkeypatch)
    _, data = run(ROOT / agent_profile, tmp_path, TASK, ScriptedExecutor("Sheets: ['A B']"))
    info = data["info"]["skillopt_context"]
    assert info["placement"] == "system"
    assert len(info["exposure_log"]) > 0
    assert all(row["exposed"] and row["surviving_ratio"] == 1.0 for row in info["exposure_log"])
    assert "<agent_skill>" in data["messages"][0]["content"]


def test_baseline_admission_and_overflow_rejection(tmp_path):
    from agent_research.optimizations.skillopt_context.runner import summary_record

    task = "debugging-01-02"
    trial = tmp_path / "tasks" / task / "jobs/job/trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir(parents=True)
    native = {
        "messages": [{"role": "assistant", "content": "Done"}],
        "info": {
            "exit_status": "Submitted",
            "skillopt_context": {"exposure_log": [{"exposed": True, "surviving_ratio": 1.0}]},
        },
    }
    (trial / "agent/mini.trajectory.json").write_text(json.dumps(native))
    (trial / "verifier/result.json").write_text(json.dumps({"missing_output": True}))
    item = {"task": task, "status": "completed", "rewards": {"reward": 0}, "metrics": {}}
    score = summary_record(ROOT / "datasets/mini-dataset", tmp_path, item, "Debugging").score
    assert score.skill_exposed and baseline_admission([score])["admitted"]

    # Context overflow must raise immediately rather than returning a score.
    native["info"]["baseline_exit_reason"] = "exit_context"
    (trial / "agent/mini.trajectory.json").write_text(json.dumps(native))
    with pytest.raises(RuntimeError, match="Context window exceeded"):
        summary_record(ROOT / "datasets/mini-dataset", tmp_path, item, "Debugging")


def test_experiment_cli_dry_run_smoke_resume_and_gepa_split_parity(tmp_path):
    from scripts.run_gepa_experiment import run as run_gepa
    from scripts.run_skillopt_experiment import run as run_skillopt

    skill_out = tmp_path / "skillopt_run"
    gepa_out = tmp_path / "gepa_run"
    dataset = ROOT / "datasets/mini-dataset"

    dry = run_skillopt(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/skillopt_v1.yaml",
            dataset=dataset,
            output=skill_out,
            phase="all",
            seed_preset=None,
            initial_skill=None,
            workers=1,
            dry_run=True,
            smoke=True,
            resume=False,
        )
    )
    assert dry["per_search_task_limit"] == dry["counts"]["val_active"] + 128

    run_skillopt(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/skillopt_v1.yaml",
            dataset=dataset,
            output=skill_out,
            phase="all",
            seed_preset="standard",
            initial_skill=None,
            workers=1,
            dry_run=False,
            smoke=True,
            resume=False,
        )
    )
    assert (skill_out / "seed_42/best_skill.md").is_file()
    assert (skill_out / "seed_42/paired_report.json").is_file()
    assert (skill_out / "seed_effects.json").is_file()

    # Resume must succeed cleanly on the completed directory.
    run_skillopt(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/skillopt_v1.yaml",
            dataset=dataset,
            output=skill_out,
            phase="all",
            seed_preset="standard",
            initial_skill=None,
            workers=1,
            dry_run=False,
            smoke=True,
            resume=True,
        )
    )

    # Split manifest must be byte-identical to GEPA on the same dataset & seed.
    run_gepa(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/gepa_v1.yaml",
            dataset=dataset,
            output=gepa_out,
            phase="audit",
            seed_preset=None,
            workers=1,
            dry_run=False,
            smoke=True,
            resume=False,
        )
    )
    assert (skill_out / "split_manifest.json").read_text() == (gepa_out / "split_manifest.json").read_text()

    # Custom initial.md dry-run works and rejects conflicting --seed-preset.
    custom_md = tmp_path / "custom_initial.md"
    custom_md.write_text("# Custom Skill\n- Start here.\n")
    custom_dry = run_skillopt(
        SimpleNamespace(
            experiment_config=ROOT / "configs/experiments/skillopt_v1.yaml",
            dataset=dataset,
            output=tmp_path / "custom_run",
            phase="all",
            seed_preset=None,
            initial_skill=custom_md,
            workers=1,
            dry_run=True,
            smoke=True,
            resume=False,
        )
    )
    assert custom_dry["protocol"]["seed_preset"] == "custom"
    with pytest.raises(ValueError, match="not both"):
        run_skillopt(
            SimpleNamespace(
                experiment_config=ROOT / "configs/experiments/skillopt_v1.yaml",
                dataset=dataset,
                output=tmp_path / "conflict",
                phase="all",
                seed_preset="weak",
                initial_skill=custom_md,
                workers=1,
                dry_run=True,
                smoke=True,
                resume=False,
            )
        )


def test_cli_intervention_exclusivity_and_dataset_snapshot(tmp_path):
    from scripts.run_harbor_task import run as run_task

    with pytest.raises(ValueError, match="Choose only one"):
        import asyncio

        asyncio.run(
            run_task(
                ROOT / "datasets/mini-dataset/debugging-01-02",
                tmp_path / "out",
                model=None,
                steps=None,
                wall=None,
                gepa_candidate=tmp_path / "a.json",
                skillopt_skill=tmp_path / "b.md",
            )
        )


def test_documentation_setup_hint_preserved_with_skillopt(tmp_path):
    import asyncio
    from pathlib import Path
    from agent_research.agents.registry import load_adapter
    from agent_research.benchmarks.harbor_agent import ResearchMiniSweAgent
    from agent_research.benchmarks.harbor_environment import load_environment_config
    from agent_research.optimizations.skillopt_context.injection import SkillOptContextRuntime

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.md").write_text("openpyxl docs")
    env_yaml = tmp_path / "env.yaml"
    env_yaml.write_text(
        yaml.safe_dump({"environment": {"type": "docker"}, "setup": {"documentation": {"enabled": True, "source": "docs"}}})
    )

    class FakeEnv:
        async def exec(self, command, **kwargs):
            return SimpleNamespace(return_code=0)

        async def upload_dir(self, source_dir, target_dir):
            return None

    agent = object.__new__(ResearchMiniSweAgent)
    agent.adapter = load_adapter(ROOT / "configs/agents/skillopt_swe.yaml")
    agent.logs_dir = tmp_path / "logs"
    agent.environment_setup = load_environment_config(env_yaml)[0]["setup"]
    asyncio.run(agent.setup(FakeEnv()))

    rt = SkillOptContextRuntime(extension_options(agent.adapter.config, "skillopt_context"))
    rendered = Template(rt.templates(agent.adapter.config["prompts"])["system_template"]).render()
    assert "/opt/agent-docs/openpyxl/index.md" in rendered
    assert "<agent_skill>" in rendered
