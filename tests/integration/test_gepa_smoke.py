import json
import subprocess
import sys

from agent_research.common.paths import ROOT


def test_cli_phases(tmp_path):
    output = tmp_path / "run"
    command = [
        sys.executable,
        str(ROOT / "scripts/run_gepa_experiment.py"),
        "--smoke",
        "--dataset",
        str(ROOT / "datasets/mini-dataset"),
        "--output",
        str(output),
    ]
    subprocess.run(command + ["--dry-run"], check=True)
    assert not output.exists()
    subprocess.run(command, check=True)
    report = json.loads((output / "seed_42/interaction_report.json").read_text())
    assert report["interaction"]["pairs"] > 0
    state = json.loads((output / "seed_42/A/search/search_state.json").read_text())
    assert any(e.get("child", {}).get("origin") == "merge" and not e["attempts"] for e in state["rounds"])
    paths = list(output.rglob("candidate.json"))
    subprocess.run(command + ["--resume"], check=True)
    assert list(output.rglob("candidate.json")) == paths


def test_standalone_h3_audits_missing_b_arm(tmp_path):
    output = tmp_path / "run"
    command = [
        sys.executable, str(ROOT / "scripts/run_gepa_experiment.py"), "--smoke",
        "--dataset", str(ROOT / "datasets/mini-dataset"), "--output", str(output),
    ]
    subprocess.run(command + ["--phase", "search"], check=True)
    subprocess.run(command + ["--phase", "evaluate", "--resume"], check=True)
    audit = output / "audit.json"
    only_a = json.loads(audit.read_text())
    assert set(only_a) == {"A"}
    subprocess.run(command + ["--phase", "h3", "--resume"], check=True)
    both = json.loads(audit.read_text())
    assert both["A"] == only_a["A"]
    assert both["B"]["admitted"]


def test_harbor_bridge_excludes_infrastructure_without_retry(tmp_path, monkeypatch):
    from agent_research.benchmarks import harbor_dataset
    from agent_research.optimizations.gepa_context.manifest import SEED
    from agent_research.optimizations.gepa_context.runner import HarborGepaEvaluator
    from gepa import Candidate

    tasks = ["template-01-01", "template-01-02"]
    calls = []

    async def launch(dataset, path, *, task_names, **kwargs):
        calls.append(task_names)
        return {
            "tasks": [
                dict(
                    task=t,
                    metrics={},
                    status="error" if len(calls) == 1 and t == tasks[0] else "completed",
                    rewards={"reward": 0.0},
                )
                for t in task_names
            ]
        }

    monkeypatch.setattr(harbor_dataset, "run_dataset", launch)
    manifest = {"tasks": {t: {"category": "Template"} for t in tasks}}
    evaluator = HarborGepaEvaluator(ROOT / "datasets/mini-dataset", tmp_path, manifest, None, None, 1, False)
    rows = evaluator.evaluate(Candidate("c0", SEED), tasks, stage="train", seed=42)
    assert calls == [tasks]
    assert rows[0].score.search_key is None
    assert [r.score.attempt_count for r in rows] == [1, 1]


def test_seed_presets_smoke_and_dry_run(tmp_path):
    import pytest
    from gepa import Candidate
    from agent_research.optimizations.gepa_context.manifest import load_seed_slots, seed_prompt_path

    exp_configs = {
        "weak": "configs/experiments/gepa_v1_qwen4b_featherless.yaml",
        "standard": "configs/experiments/gepa_v1_qwen4b_featherless_standard.yaml",
        "strong": "configs/experiments/gepa_v1_qwen4b_featherless_strong.yaml",
    }
    for preset, rel in exp_configs.items():
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_gepa_experiment.py"),
                "--dataset",
                str(ROOT / "datasets/mini-dataset"),
                "--output",
                str(tmp_path / f"dry-{preset}"),
                "--experiment-config",
                str(ROOT / rel),
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(res.stdout)
        assert payload["protocol"]["seed_preset"] == preset
        assert payload["protocol"]["sources"]["A"]["prompts"]["path"] == str(seed_prompt_path(preset))
        assert not (tmp_path / f"dry-{preset}").exists()

    for preset in ("standard", "strong"):
        output = tmp_path / f"smoke-{preset}"
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_gepa_experiment.py"),
            "--smoke",
            "--dataset",
            str(ROOT / "datasets/mini-dataset"),
            "--output",
            str(output),
            "--seed-preset",
            preset,
        ]
        subprocess.run(cmd, check=True)
        protocol = json.loads((output / "run_protocol.json").read_text())
        assert protocol["seed_preset"] == preset
        assert protocol["sources"]["A"]["prompts"]["path"] == str(seed_prompt_path(preset))
        dose0 = json.loads((output / "seed_42/A/search/checkpoints/dose_0.json").read_text())
        assert dose0["sha256"] == Candidate("c0", load_seed_slots(preset)).sha256

        other = "weak" if preset == "standard" else "standard"
        bad = subprocess.run(
            cmd[:-1] + [other, "--resume"], capture_output=True, text=True
        )
        assert bad.returncode != 0
        assert "seed_preset" in bad.stderr
