import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent_research.agents.codebuddy.adapter import CodeBuddyAdapter
from agent_research.agents.codebuddy.session import Session
from agent_research.agents.registry import load_adapter
from agent_research.common.config import compose_config, extension_options
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context import tools as gepa_tools
from agent_research.optimizations.gepa_context.audit import baseline_admission, run_canary_check
from agent_research.optimizations.gepa_context.injection import GepaContextRuntime
from agent_research.optimizations.gepa_context.manifest import SEED, GepaContextConfig, ToolDescriptionsConfig
from agent_research.optimizations.gepa_context.runner import apply_candidate, summary_record
from agent_research.prompts import load_prompts
from gepa import Candidate, EvalScore, tool_slot_name


def _sample_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a bash command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string", "description": "Shell command"}},
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "view_xlsx",
                "description": "Inspect workbook sheets",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string", "description": "Path to xlsx"}},
                    "required": ["file_path"],
                },
            },
        },
    ]


def test_catalog_filter_specs_and_cow_apply():
    raw = _sample_tools()
    catalog = gepa_tools.normalize_tool_catalog(raw)
    assert [item["name"] for item in catalog] == ["bash", "view_xlsx"]

    with pytest.raises(ValueError, match="missing from discovered catalog"):
        gepa_tools.filter_tool_catalog(catalog, include=["bash", "nope"])

    filtered = gepa_tools.filter_tool_catalog(catalog, include=["bash", "view_xlsx"], exclude=[])
    append_cfg = ToolDescriptionsConfig(enabled=True, mode="append")
    specs, seeds = gepa_tools.build_tool_slot_specs(filtered, append_cfg)
    assert seeds == {"tool_desc:bash": "", "tool_desc:view_xlsx": ""}
    assert all(s.allow_empty for s in specs)
    assert specs[0].context["max_chars"] == 1200
    assert len(specs[0].context["base_description_preview"]) <= 400

    long_raw = [{"type": "function", "function": {"name": "Bash", "description": "x" * 1000, "parameters": {}}}]
    long_specs, _ = gepa_tools.build_tool_slot_specs(gepa_tools.normalize_tool_catalog(long_raw), append_cfg)
    assert len(long_specs[0].context["base_description_preview"]) == 400
    assert long_specs[0].context["base_description_chars"] == 1000

    replace_cfg = ToolDescriptionsConfig(enabled=True, mode="replace", default_max_chars=10, replace_headroom_chars=25)
    rep_specs, rep_seeds = gepa_tools.build_tool_slot_specs(filtered, replace_cfg)
    assert rep_seeds["tool_desc:bash"] == "Execute a bash command"
    assert rep_specs[0].max_chars == len("Execute a bash command") + 25
    assert "base_description_preview" not in rep_specs[0].context
    assert not rep_specs[0].allow_empty

    # Copy-on-write: untouched tool reused by identity, modified tool shares parameters by identity.
    effective, sha, exposures = gepa_tools.apply_tool_descriptions(
        raw,
        tool_slots={"tool_desc:bash": "", "tool_desc:view_xlsx": "List sheets first."},
        mode="append",
    )
    assert effective[0] is raw[0]
    assert effective[1] is not raw[1]
    assert effective[1]["function"]["parameters"] is raw[1]["function"]["parameters"]
    assert effective[1]["function"]["description"] == "Inspect workbook sheets\n\nList sheets first."
    assert raw[1]["function"]["description"] == "Inspect workbook sheets"
    assert exposures["tool_desc:bash"]["exposed"] is True
    assert exposures["tool_desc:bash"]["surviving_chars"] == 0
    assert exposures["tool_desc:bash"]["surviving_ratio"] == 1.0
    assert exposures["tool_desc:view_xlsx"]["exposed"] is True
    assert sha

    # Explicit alias and unmatched slot reporting.
    aliased, _, alias_exp = gepa_tools.apply_tool_descriptions(
        [{"type": "function", "function": {"name": "Bash", "description": "Run shell", "parameters": {}}}],
        tool_slots={"tool_desc:bash": "Prefer python3.", "tool_desc:missing": "Unused"},
        mode="append",
        aliases={"bash": "Bash"},
    )
    assert aliased[0]["function"]["description"] == "Run shell\n\nPrefer python3."
    assert alias_exp["tool_desc:bash"]["exposed"] is True
    assert alias_exp["tool_desc:bash"]["tool_names"] == ["Bash"]
    assert alias_exp["tool_desc:missing"]["exposed"] is False


def test_runtime_memoization_and_canary_isolation(monkeypatch):
    raw = _sample_tools()
    runtime = GepaContextRuntime(
        {
            "slots": SEED | {"tool_desc:bash": "Quote paths.", "tool_desc:view_xlsx": ""},
            "tool_descriptions": {"enabled": True, "mode": "append"},
        }
    )
    calls = []
    orig = gepa_tools.apply_tool_descriptions

    def counted(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr("agent_research.optimizations.gepa_context.injection.apply_tool_descriptions", counted)
    first = runtime.apply_tools(raw)
    second = runtime.apply_tools(raw)
    assert first is second and len(calls) == 1
    runtime.audit([{"role": "system", "content": SEED["system_role"]}], tools=first)
    assert len(calls) == 1
    assert runtime.log[-1]["slots"]["tool_desc:bash"]["exposed"] is True
    assert "tools_sha256" in runtime.log[-1]

    # Cache invalidates when upstream description changes.
    changed_raw = [raw[0] | {"function": raw[0]["function"] | {"description": "Changed"}}, raw[1]]
    third = runtime.apply_tools(changed_raw)
    assert third is not first and len(calls) == 2

    # Disabled tool_descriptions keeps legacy exposure_log shape.
    plain_runtime = GepaContextRuntime({"slots": SEED})
    plain_runtime.audit([{"role": "system", "content": SEED["system_role"]}])
    assert "tools_sha256" not in plain_runtime.log[-1]

    # Canary check verifies message/tool isolation even when optimize_context_slots=False.
    prompts = load_prompts(ROOT / "configs/prompts/gepa_swe.yaml")
    canary = run_canary_check(
        prompts,
        "after_first_view_xlsx",
        SEED | {"tool_desc:bash": "", "tool_desc:view_xlsx": ""},
        tools=raw,
        tool_descriptions={"enabled": True, "mode": "append"},
        optimize_context_slots=False,
    )
    assert canary["changed_calls"]["tool_desc:bash"] == list(range(1, 8))
    assert canary["changed_calls"]["tool_desc:view_xlsx"] == list(range(1, 8))
    assert baseline_admission(
        [EvalScore("t", "completed", 1.0, 1.0, 1.0, exposed_slots=("system_role", "task_framing", "tool_desc:bash"),
                   delivery="delivered", exit_status="Submitted", model_responded=True)],
        required_slots={"system_role", "task_framing", "tool_desc:bash"},
    )["admitted"]


def test_config_manifest_validation_and_prompt_merge(tmp_path):
    with pytest.raises(ValueError, match="require tool_descriptions.enabled=true"):
        GepaContextConfig.model_validate({"slots": SEED | {"tool_desc:bash": "x"}})
    with pytest.raises(ValueError, match="optimize_context_slots or enabled tool_descriptions"):
        GepaContextConfig.model_validate({"optimize_context_slots": False})

    cfg_path = tmp_path / "agent.yaml"
    base = yaml.safe_load((ROOT / "configs/agents/gepa_swe.yaml").read_text())
    base["prompt_config"] = str(ROOT / "configs/prompts/gepa_swe.yaml")
    base["extensions"][0]["tool_descriptions"] = {"enabled": True, "mode": "append"}
    base["extensions"][0]["slots"] = SEED | {"tool_desc:bash": "Check paths."}
    cfg_path.write_text(yaml.safe_dump(base))

    composed, _ = compose_config(cfg_path, prompt_config=ROOT / "configs/prompts/gepa_swe_standard.yaml")
    ext = extension_options(composed, "gepa_context")
    assert ext["slots"]["tool_desc:bash"] == "Check paths."
    assert "Task Protocol" in ext["slots"]["task_framing"]

    cand = Candidate("c1", ext["slots"] | {"tool_desc:bash": "Updated bash hint."})
    cand_path = tmp_path / "cand.json"
    cand_path.write_text(json.dumps(cand.record()))
    apply_candidate(composed, cand_path)
    assert extension_options(composed, "gepa_context")["slots"]["tool_desc:bash"] == "Updated bash hint."


def test_all_four_harnesses_inject_tool_descriptions_and_count_tokens(tmp_path, monkeypatch):
    from test_module_parity import TASK, SWE_COMPARED, ScriptedExecutor, micro_fixture, patch_swe_scripted_runtime, same, same_metrics

    patch_swe_scripted_runtime(monkeypatch)
    # 1-3: mini_swe (bash-only and ssb-tools), micro, and swe_agent
    for base_name in ("gepa_office.yaml", "gepa_swe.yaml"):
        base = yaml.safe_load((ROOT / "configs/agents" / base_name).read_text())
        base["prompt_config"] = str(ROOT / f"configs/prompts/{base_name}")
        ext = next(item for item in base["extensions"] if item["name"] == "gepa_context")
        ext["tool_descriptions"] = {"enabled": True, "mode": "append"}
        ext["slots"] = SEED | {"tool_desc:bash": "ALWAYS_USE_PYTHON3_TOOL_HINT"}
        agent_cfg = tmp_path / f"mini_{base_name}"
        agent_cfg.write_text(yaml.safe_dump(base))
        micro_dir = tmp_path / f"micro_{base_name}"
        micro_dir.mkdir()
        micro_cfg = micro_fixture(agent_cfg, micro_dir)

        swe_base = yaml.safe_load(agent_cfg.read_text())
        swe_base["harness"] = {"name": "swe_agent"}
        swe_cfg = tmp_path / f"swe_{base_name}"
        swe_cfg.write_text(yaml.safe_dump(swe_base))

        mini_adapter = load_adapter(agent_cfg)
        micro_adapter = load_adapter(micro_cfg)
        swe_adapter = load_adapter(swe_cfg)
        assert [t["function"]["name"] for t in mini_adapter.discover_tools()] == [
            t["function"]["name"] for t in micro_adapter.discover_tools()
        ]
        assert any(t["function"]["name"] == "bash" for t in swe_adapter.discover_tools())

        # Run scripted parity across mini_swe, micro, and swe_agent.
        from test_module_parity import run as run_parity

        out_mini_dir = tmp_path / f"out_mini_{base_name}"
        out_micro_dir = tmp_path / f"out_micro_{base_name}"
        out_swe_dir = tmp_path / f"out_swe_{base_name}"
        for d in (out_mini_dir, out_micro_dir, out_swe_dir):
            d.mkdir()
        out_mini = run_parity(agent_cfg, out_mini_dir, TASK, ScriptedExecutor("Sheets: ['A']"))[1]
        out_micro = run_parity(micro_cfg, out_micro_dir, TASK, ScriptedExecutor("Sheets: ['A']"))[1]
        out_swe = run_parity(swe_cfg, out_swe_dir, TASK, ScriptedExecutor("Sheets: ['A']"))[1]
        same(out_mini, out_micro)
        same_metrics(out_mini, out_swe, keys=SWE_COMPARED)
        for data in (out_mini, out_micro, out_swe):
            log = data["info"]["gepa_context"]["exposure_log"]
            assert log and all(row["slots"]["tool_desc:bash"]["exposed"] for row in log)
            assert all("tools_sha256" in row for row in log)

    # Verify mini_swe bash-only real _request path actually transmits modified self.tools, updates count_tokens,
    # and strips tools on _summary.
    sent_calls = []
    monkeypatch.setattr("litellm.completion", lambda **kw: sent_calls.append(kw) or SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="sum", tool_calls=[]))],
        usage=None,
    ))
    from agent_research.agents.mini_swe.extensions import ComposedModel

    plain_model = ComposedModel(
        model_name="openai/test",
        gepa=GepaContextRuntime({"slots": SEED}),
        ssb_tools=False,
    )
    model = ComposedModel(
        model_name="openai/test",
        gepa=GepaContextRuntime(
            {
                "slots": SEED | {"tool_desc:bash": "CUSTOM_BASH_RULE " * 20},
                "tool_descriptions": {"enabled": True, "mode": "append"},
            }
        ),
        ssb_tools=False,
    )
    assert model.count_tokens([{"role": "user", "content": "hi"}]) > plain_model.count_tokens([{"role": "user", "content": "hi"}])
    model._request([{"role": "user", "content": "hi"}])
    model._request([{"role": "user", "content": "summarize"}], _summary=True)
    assert "CUSTOM_BASH_RULE" in sent_calls[0]["tools"][0]["function"]["description"]
    assert "tools" not in sent_calls[1]

    # 4: codebuddy Session + zero-LLM probe
    cb_cfg = yaml.safe_load((ROOT / "configs/agents/codebuddy_gepa.yaml").read_text())
    cb_cfg["prompt_config"] = str(ROOT / "configs/prompts/codebuddy.yaml")
    cb_cfg["extensions"][0]["tool_descriptions"] = {"enabled": True, "mode": "append"}
    cb_cfg["extensions"][0]["slots"] = SEED | {"tool_desc:Bash": "CB_BASH_HINT", "tool_desc:view_xlsx": "CB_VIEW_HINT"}
    cb_path = tmp_path / "cb.yaml"
    cb_path.write_text(yaml.safe_dump(cb_cfg))
    cb_adapter = CodeBuddyAdapter(cb_path)
    smoke_names = [t["function"]["name"] for t in cb_adapter.discover_tools(smoke=True)]
    assert smoke_names[:6] == ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]
    assert "view_xlsx" in smoke_names and "submit" in smoke_names

    # Mock worker.py first-frame zero-LLM probe
    fake_worker = tmp_path / "fake_probe_worker.py"
    fake_worker.write_text(
        "import json, sys\n"
        "_ = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'kind': 'request', 'value': {'outcomes': {}, 'request': {'model': 'trial', 'tools': ["
        "{'type': 'function', 'function': {'name': 'Bash', 'description': 'Native bash', 'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}"
        "], 'messages': []}}}), flush=True)\n"
        "reply = json.loads(sys.stdin.readline())\n"
        "assert reply == {'stop': True}\n"
    )
    cb_adapter.container_command = ([sys.executable, str(fake_worker)], "fake-cli")
    probed = cb_adapter.discover_tools(smoke=False)
    assert [t["function"]["name"] for t in probed] == ["Bash", "submit", "view_xlsx"]

    session = Session(cb_adapter, "task", {"name": "openai/test", "api_key": None, "base_url": None}, True, 5)
    raw_cb = [{"type": "function", "function": {"name": "Bash", "description": "Native bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
    session.request({"outcomes": {}, "request": {"model": "trial", "tools": raw_cb, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}})
    by_name = {t["function"]["name"]: t for t in session.tools}
    assert "CB_BASH_HINT" in by_name["Bash"]["function"]["description"]
    assert "CB_VIEW_HINT" in by_name["view_xlsx"]["function"]["description"]
    assert session.gepa.log[-1]["slots"]["tool_desc:Bash"]["exposed"] is True
    assert session.gepa.log[-1]["slots"]["tool_desc:view_xlsx"]["exposed"] is True

    # summary_record reads dynamic tool_desc:* slots from exposure_log
    trial = tmp_path / "sum" / "tasks" / "debugging-01-02" / "jobs/j/t"
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir(parents=True)
    (trial / "agent/m.trajectory.json").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "ok"}], "info": {"exit_status": "Submitted", "gepa_context": {"exposure_log": session.gepa.log}}})
    )
    (trial / "verifier/result.json").write_text(json.dumps({"missing_output": False}))
    score = summary_record(
        ROOT / "datasets/mini-dataset",
        tmp_path / "sum",
        {"task": "debugging-01-02", "status": "completed", "rewards": {"reward": 1}, "metrics": {}},
        "Debugging",
    ).score
    assert "tool_desc:Bash" in score.exposed_slots and "tool_desc:view_xlsx" in score.exposed_slots


@pytest.mark.parametrize("optimize_context_slots", [True, False])
def test_run_gepa_experiment_smoke_with_tool_descriptions_and_resume(tmp_path, optimize_context_slots):
    from scripts.run_gepa_experiment import run as run_gepa

    agent_cfg = yaml.safe_load((ROOT / "configs/agents/codebuddy_gepa.yaml").read_text())
    agent_cfg["prompt_config"] = str(ROOT / "configs/prompts/codebuddy.yaml")
    agent_cfg["extensions"][0]["optimize_context_slots"] = optimize_context_slots
    agent_cfg["extensions"][0]["tool_descriptions"] = {
        "enabled": True,
        "mode": "append" if optimize_context_slots else "replace",
        "include": ["Bash", "view_xlsx", "submit"],
    }
    agent_path = tmp_path / "agent.yaml"
    agent_path.write_text(yaml.safe_dump(agent_cfg))

    exp_cfg = yaml.safe_load((ROOT / "configs/experiments/gepa_v1_codebuddy.yaml").read_text())
    exp_cfg["agent_config"] = str(agent_path)
    exp_cfg.pop("timing_b_config", None)
    exp_cfg["search"]["max_candidates"] = 2
    exp_cfg["search"]["max_eval_calls"] = 16
    exp_path = tmp_path / "exp.yaml"
    exp_path.write_text(yaml.safe_dump(exp_cfg))

    out = tmp_path / "out"
    dry = run_gepa(
        SimpleNamespace(
            experiment_config=exp_path,
            dataset=ROOT / "datasets/mini-dataset",
            output=out,
            phase="search",
            split_file=None,
            seed_preset=None,
            workers=1,
            seeds=[42],
            dry_run=True,
            smoke=True,
            resume=False,
        )
    )
    assert not out.exists() and "tool_catalog_sha256" in dry["protocol"]

    run_gepa(
        SimpleNamespace(
            experiment_config=exp_path,
            dataset=ROOT / "datasets/mini-dataset",
            output=out,
            phase="search",
            split_file=None,
            seed_preset=None,
            workers=1,
            seeds=[42],
            dry_run=False,
            smoke=True,
            resume=False,
        )
    )
    catalog_snap = out / "config_snapshot/tool_catalog.json"
    assert catalog_snap.is_file()
    assert [e["name"] for e in json.loads(catalog_snap.read_text())] == ["Bash", "Read", "Write", "Edit", "Glob", "Grep", "submit", "view_xlsx"]

    rounds = json.loads((out / "seed_42/A/search/search_state.json").read_text())["rounds"]
    assert rounds
    if not optimize_context_slots:
        for row in rounds:
            for slot in row.get("child", {}).get("updated_slots", []):
                assert slot.startswith("tool_desc:")

    # Resume reuses tool_catalog.json and completes cleanly.
    res = run_gepa(
        SimpleNamespace(
            experiment_config=exp_path,
            dataset=ROOT / "datasets/mini-dataset",
            output=out,
            phase="evaluate",
            split_file=None,
            seed_preset=None,
            workers=1,
            seeds=[42],
            dry_run=False,
            smoke=True,
            resume=True,
        )
    )
    assert Path(res["output"]) == out
