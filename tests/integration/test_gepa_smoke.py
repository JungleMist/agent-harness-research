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
