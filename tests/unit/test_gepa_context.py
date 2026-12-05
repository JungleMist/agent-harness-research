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


def test_missing_scores_and_interaction():
    def arm(vals):
        return {str(i): EvalScore(str(i), "completed", v) for i, v in enumerate(vals)}

    clusters = {"0": "a", "1": "b", "2": "b"}
    a, b = arm([0, 1, 1]), arm([1, 1, None])
    report = paired(a, b, clusters, n_bootstrap=100)
    assert report["delta_pp"] == 50 and report["manski_pp"] == pytest.approx([0, 100 / 3])
    assert interaction(a, b, a, b, clusters, n_bootstrap=100)["interaction"]["cluster_ci_pp"] == [0, 0]


def test_continuous_primary_metric():
    def arm(vals):
        return {
            str(i): EvalScore(str(i), "completed", 0.0, modification_accuracy=v)
            for i, v in enumerate(vals)
        }

    clusters = {"0": "a", "1": "b", "2": "b"}
    a, b = arm([0.1, 0.2, None]), arm([0.3, 0.2, 0.5])
    report = paired(a, b, clusters, metric="modification_accuracy", n_bootstrap=100)
    assert report["primary_metric"] == "modification_accuracy"
    assert report["pairs"] == 2 and report["delta_pp"] == pytest.approx(10)
    assert report["manski_pp"] is None
    assert report["control"]["primary_mean"] == pytest.approx(0.15)
    assert interaction(
        a, b, a, b, clusters, metric="modification_accuracy", n_bootstrap=100
    )["interaction"]["pairs"] == 2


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
