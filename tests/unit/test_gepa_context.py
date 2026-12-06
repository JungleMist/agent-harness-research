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
