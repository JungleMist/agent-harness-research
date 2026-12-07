import pytest
from test_module_parity import TASK, ScriptedExecutor, micro_fixture, run, same

from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import interaction, paired
from agent_research.optimizations.gepa_context.audit import run_canary_check
from agent_research.optimizations.gepa_context.splits import split_dataset
from agent_research.prompts import load_prompts
from gepa import EvalScore


def test_grouping():
    manifest = split_dataset(ROOT / "datasets/mini-dataset")
    rows = manifest["tasks"]
    for family in ("debugging-01", "financial-model-01", "financial-model-02"):
        assert len({r["cluster_id"] for k, r in rows.items() if k.startswith(family)}) == 1
    assert rows["template-01-01"]["cluster_id"] != rows["template-01-02"]["cluster_id"]
    memberships = [{rows[t]["cluster_id"] for t in manifest[k]} for k in ("train", "val", "test")]
    assert sum(map(len, memberships)) == len(set.union(*memberships))


@pytest.mark.parametrize(
    "profile,trigger", [("gepa_swe", "after_first_view_xlsx"), ("gepa_swe_timing_b", "after_first_bash")]
)
def test_actual_harness_parity(tmp_path, profile, trigger):
    p = ROOT / f"configs/agents/{profile}.yaml"
    a, b = [
        run(config, tmp_path, TASK, ScriptedExecutor("Sheets: ['A B']"))[1]
        for config in (p, micro_fixture(p, tmp_path))
    ]
    same(a, b)
    assert (
        a["info"]["context_management"]["context_requests"]
        == b["info"]["context_management"]["context_requests"]
    )
    log = a["info"]["gepa_context"]["exposure_log"]
    assert log == b["info"]["gepa_context"]["exposure_log"]
    assert sum(r["trigger_event"] == trigger for r in log) == 1
    assert all("<state_reminder>" not in str(m.get("content")) for m in a["messages"])
    assert run_canary_check(load_prompts(ROOT / "configs/prompts/gepa_swe.yaml"), trigger)["changed_calls"][
        "turn_state_reminder"
    ]


def test_paired_binary_first_and_infrastructure_exclusion():
    clusters = {k: k for k in ("win", "tie", "infra")}
    a = {k: EvalScore(k, "completed", 0, 0, 1) for k in clusters}
    b = {
        "win": EvalScore("win", "completed", 1, 0, 0),
        "tie": EvalScore("tie", "completed", 0, 0.4, 1),
        "infra": EvalScore("infra", "error", 1, 1, 1),
    }
    report = paired(a, b, clusters, n_bootstrap=100)
    assert report["pairs"] == 2 and report["delta_pp"] == 50
    assert report["wins"] == 2
    assert report["accuracy_mean"]["delta_pp"] == pytest.approx(-15)
    assert report["treatment"]["excluded_tasks"] == ["infra"]
    h3 = interaction(a, b, a, b, clusters, n_bootstrap=100)
    assert h3["interaction"]["cluster_ci_pp"] == [0, 0]
    assert h3["accuracy_mean"]["interaction"]["pairs"] == 2


def test_partial_exposure_and_literal_rendering():
    from jinja2 import Template

    from agent_research.optimizations.gepa_context.injection import (
        GepaContextRuntime,
        audit_outbound_exposure,
    )
    from agent_research.optimizations.gepa_context.manifest import SEED

    text = "Use {{instruction}} literally."
    rt = GepaContextRuntime({"slots": SEED | {"system_role": text}})
    prompts = rt.templates(load_prompts(ROOT / "configs/prompts/gepa_swe.yaml"))
    assert text in Template(prompts["system_template"]).render(instruction="unexpected")
    original = {"role": "tool", "tool_call_id": "t", "content": "message\nRecover carefully."}
    preview = original | {"content": "message\nRecover..."}
    row = audit_outbound_exposure([preview], {"error": "Recover carefully."}, 1, None, [original])
    assert row["slots"]["error"]["surviving_chars"] == 7
    assert not row["slots"]["error"]["exposed"]


def test_seed_override_and_candidate_protocol(tmp_path):
    import json
    from gepa import Candidate
    from agent_research.common.config import compose_config
    from agent_research.common.llm import resolve_sampling_config
    from agent_research.optimizations.gepa_context.manifest import SEED
    from agent_research.optimizations.gepa_context.runner import apply_candidate

    c = Candidate("child", SEED | {"format_recovery": "Call once."})
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(c.record()))
    config, _ = compose_config(ROOT / "configs/agents/gepa_swe.yaml")
    assert apply_candidate(config, path)["sha256"] == c.sha256
    assert config["extensions"][0]["slots"] == dict(c.slots)
    assert resolve_sampling_config({"seed": 0})["seed"] == 0
    assert "seed" not in resolve_sampling_config({})


def test_real_baseline_missing_workbook_without_reminder(tmp_path):
    import json
    from dataclasses import replace
    from agent_research.optimizations.gepa_context.audit import baseline_admission
    from agent_research.optimizations.gepa_context.runner import summary_record
    from gepa.types import SLOT_NAMES

    task = "debugging-01-02"
    trial = tmp_path / "tasks" / task / "jobs/job/trial"
    for directory in ("agent", "verifier"):
        (trial / directory).mkdir(parents=True)
    slots = {s: {"exposed": s in {"system_role", "task_framing"}} for s in SLOT_NAMES}
    native = {
        "messages": [{"role": "assistant", "content": "Done"}],
        "info": {"exit_status": "Submitted", "gepa_context": {"exposure_log": [{"slots": slots}]}},
    }
    (trial / "agent/mini.trajectory.json").write_text(json.dumps(native))
    (trial / "verifier/result.json").write_text(json.dumps({"missing_output": True}))
    item = dict(task=task, status="completed", rewards={"reward": 0}, metrics={})
    score = summary_record(ROOT / "datasets/mini-dataset", tmp_path, item, "Debugging").score
    assert score.delivery == "missing" and score.search_key == (0, 0)
    assert baseline_admission([score]) == dict(measurable_tasks=1, reminder_exposed_tasks=0, admitted=True)
    assert not baseline_admission([replace(score, status="error")])["admitted"]
    assert not baseline_admission([replace(score, model_responded=False)])["admitted"]


def test_seed_presets_and_canary_exposure():
    from gepa import Candidate
    from gepa.validation import validate
    from agent_research.optimizations.gepa_context.manifest import (
        SEED,
        SEED_PROMPT_PATHS,
        load_seed_slots,
        seed_prompt_path,
    )

    skeletons = {}
    slots_by_preset = {}
    hashes = set()
    for preset in ("weak", "standard", "strong"):
        path = seed_prompt_path(preset)
        assert path == (ROOT / SEED_PROMPT_PATHS[preset]).resolve()
        skeletons[preset] = load_prompts(path)
        slots = load_seed_slots(preset)
        ok, reason = validate(slots)
        assert ok, f"{preset}: {reason}"
        slots_by_preset[preset] = slots
        hashes.add(Candidate("c0", slots).sha256)
        for trigger in ("after_first_view_xlsx", "after_first_bash"):
            changed = run_canary_check(skeletons[preset], trigger, slots)["changed_calls"]
            assert changed["turn_state_reminder"]

    assert skeletons["weak"] == skeletons["standard"] == skeletons["strong"]
    assert slots_by_preset["weak"] == SEED
    assert len(hashes) == 3

    totals = {p: sum(map(len, s.values())) for p, s in slots_by_preset.items()}
    assert totals["weak"] < totals["standard"] < totals["strong"]

    std_text = "\n".join(slots_by_preset["standard"].values())
    assert "Task Protocol" in std_text
    assert "Input" in std_text and "Output" in std_text
    assert "Workflow" in std_text and "submit" in std_text

    strong_text = "\n".join(slots_by_preset["strong"].values())
    for marker in ("Workflow", "view_xlsx", "bash", "submit", "openpyxl.load_workbook", "libreoffice", "data_only"):
        assert marker in strong_text


@pytest.mark.parametrize("preset", ("standard", "strong"))
def test_seed_preset_parity_with_mini_and_micro(tmp_path, preset):
    import yaml
    from agent_research.optimizations.gepa_context.manifest import load_seed_slots

    agent_yaml = tmp_path / f"gepa_{preset}.yaml"
    base = yaml.safe_load((ROOT / "configs/agents/gepa_swe.yaml").read_text())
    base["prompt_config"] = str(ROOT / "configs/prompts/gepa_swe.yaml")
    base["extensions"][0]["seed_preset"] = preset
    agent_yaml.write_text(yaml.safe_dump(base))

    a, b = [
        run(config, tmp_path, TASK, ScriptedExecutor("Sheets: ['A B']"))[1]
        for config in (agent_yaml, micro_fixture(agent_yaml, tmp_path))
    ]
    same(a, b)
    log = a["info"]["gepa_context"]["exposure_log"]
    assert log == b["info"]["gepa_context"]["exposure_log"]
    assert sum(r["trigger_event"] == "after_first_view_xlsx" for r in log) == 1
    assert load_seed_slots(preset)["system_role"] in a["messages"][0]["content"]


def test_seed_preset_composition_and_errors(tmp_path):
    import json
    import yaml
    from gepa import Candidate
    from agent_research.common.config import compose_config, extension_options
    from agent_research.optimizations.gepa_context.manifest import load_seed_slots, seed_prompt_path
    from agent_research.optimizations.gepa_context.runner import apply_candidate

    for preset in ("weak", "standard", "strong"):
        cfg, sources = compose_config(
            ROOT / "configs/agents/gepa_swe.yaml", prompt_config=seed_prompt_path(preset)
        )
        ext = extension_options(cfg, "gepa_context")
        assert ext["seed_preset"] == preset
        assert ext["slots"] == load_seed_slots(preset)
        assert sources["prompts"]["path"] == str(seed_prompt_path(preset))

    # Agent YAML seed_preset selects matching prompt YAML and overrides base gepa_swe prompt_config.
    agent_strong = tmp_path / "agent_strong.yaml"
    base = yaml.safe_load((ROOT / "configs/agents/gepa_swe.yaml").read_text())
    base["prompt_config"] = str(ROOT / "configs/prompts/gepa_swe.yaml")
    base["extensions"][0]["seed_preset"] = "strong"
    agent_strong.write_text(yaml.safe_dump(base))
    cfg, sources = compose_config(agent_strong)
    assert extension_options(cfg, "gepa_context")["slots"] == load_seed_slots("strong")
    assert sources["prompts"]["path"] == str(seed_prompt_path("strong"))

    # CLI prompt_config overrides agent seed_preset.
    cfg, sources = compose_config(agent_strong, prompt_config=seed_prompt_path("standard"))
    assert extension_options(cfg, "gepa_context")["seed_preset"] == "standard"
    assert extension_options(cfg, "gepa_context")["slots"] == load_seed_slots("standard")

    # Conflicting non-default prompt_config and seed_preset fail at config time.
    base["prompt_config"] = str(seed_prompt_path("strong"))
    base["extensions"][0]["seed_preset"] = "standard"
    agent_conflict = tmp_path / "agent_conflict.yaml"
    agent_conflict.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="conflicts"):
        compose_config(agent_conflict)

    # Using a gepa_slots prompt config without gepa_context fails.
    with pytest.raises(ValueError, match="gepa_context"):
        compose_config(ROOT / "configs/agents/mini_swe_harbor.yaml", prompt_config=seed_prompt_path("standard"))

    # Snapshot + apply_candidate round-trip preserves candidate slots.
    cfg, _ = compose_config(agent_strong)
    candidate = Candidate("c1", load_seed_slots("strong") | {"format_recovery": "Single tool call only."})
    cand_path = tmp_path / "candidate.json"
    cand_path.write_text(json.dumps(candidate.record()))
    apply_candidate(cfg, cand_path)
    snapshot = tmp_path / "effective.yaml"
    snapshot.write_text(yaml.safe_dump(cfg))
    reloaded, _ = compose_config(snapshot)
    assert extension_options(reloaded, "gepa_context")["slots"] == dict(candidate.slots)
