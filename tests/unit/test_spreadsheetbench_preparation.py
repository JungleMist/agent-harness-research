"""Project interfaces and immutable resource contracts for data preparation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
from agent_research.benchmarks.adapters.spreadsheetbench_v2.adapter import ASSETS, RESOURCES, TEMPLATE, SpreadsheetBenchV2Adapter
from agent_research.benchmarks.adapters.spreadsheetbench_v2.build_image import main as build_image

ROOT = Path(__file__).resolve().parents[2]


def test_resource_snapshots_match_original_provenance():
    provenance = json.loads((RESOURCES / "provenance.json").read_text())
    for relative, expected in provenance["local_source_sha256"].items():
        assert hashlib.sha256((RESOURCES / Path(relative).name).read_bytes()).hexdigest() == expected
    assert (ASSETS / "LICENSE.adapter").is_file()
    assert (ASSETS / "migration_provenance.json").is_file()
    assert list((TEMPLATE / "environment/wheels").glob("*.whl"))
    assert SpreadsheetBenchV2Adapter.default_image() == "spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb"


@pytest.mark.parametrize("args", [[], ["--dataset-root", "input"], ["--output-dir", "output"]])
def test_prepare_requires_explicit_source_and_output(args, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_spreadsheetbench.py"), *args],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2
    assert not list(tmp_path.iterdir())


def test_build_shared_image_uses_manifest_once(tmp_path, monkeypatch):
    context = tmp_path / "_shared_environment"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM scratch\n")
    manifest = {"adapter": "spreadsheetbench-v2", "shared_environment": {
        "directory": "_shared_environment", "docker_image": "example:test"}}
    (tmp_path / "conversion_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["build", "--tasks-dir", str(tmp_path)])
    with patch("agent_research.benchmarks.adapters.spreadsheetbench_v2.build_image.subprocess.run") as run:
        build_image()
    run.assert_called_once_with(["docker", "build", "-t", "example:test", str(context)], check=True)
    manifest["shared_environment"]["directory"] = "../outside"
    (tmp_path / "conversion_manifest.json").write_text(json.dumps(manifest))
    with patch("agent_research.benchmarks.adapters.spreadsheetbench_v2.build_image.subprocess.run") as run:
        with pytest.raises(ValueError):
            build_image()
    run.assert_not_called()


def test_output_cannot_replace_adapter_resources(tmp_path):
    for output in (ASSETS, ASSETS.parent, ASSETS / "generated"):
        with pytest.raises(ValueError, match="adapter package"):
            SpreadsheetBenchV2Adapter(output, tmp_path / "raw").run()
