"""Contract tests using real records from a supplied local v2 dataset."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path


from agent_research.benchmarks.adapters.spreadsheetbench_v2.adapter import (
    ASSETS, RESOURCES, TEMPLATE, SpreadsheetBenchV2Adapter, source_file,
)

ROOT = Path(__file__).resolve().parents[2]


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.data = self.work / "dataset with spaces"
        # Conversion byte-copies workbooks; tiny opaque fixtures need no workbook library.
        # Optional real-data coverage is a separate integration test.
        for category, task_id in (("Debugging", "09_02"), ("Financial_Model", "01_01"), ("Template", "01_01")):
            root = self.data / category
            root.mkdir(parents=True)
            name = "Embedded Hardcodes_input.xlsx" if category == "Debugging" else "Example input.xlsx"
            record = {"id": task_id, "instruction": "Repair @NAME@ exactly.", "answer_position": "Sheet1!A1",
                      "spreadsheet_path": name, "golden_response_path": "golden.xlsx"}
            (root / "dataset.json").write_text(json.dumps([record]))
            (root / name).write_bytes(b"input fixture")
            (root / "golden.xlsx").write_bytes(b"golden fixture")
        visual = self.data / "Visualization"
        visual.mkdir()
        (visual / "dataset.json").write_text(json.dumps([{"id": str(i)} for i in range(24)]))
        self.output = self.work / "converted"

    def adapter(self, **kwargs):
        return SpreadsheetBenchV2Adapter(self.output, self.data, **kwargs)

    def test_project_cli_converts_with_no_site_packages_or_network(self):
        # No site-packages, original source checkout, network, or shell helpers.
        code = """
import runpy, sys
def block(event, args):
    if event.startswith('socket.') or event == 'subprocess.Popen':
        raise RuntimeError('Network/subprocess use prohibited in offline conversion')
sys.addaudithook(block)
sys.path.insert(0, sys.argv.pop(1))
entry = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(entry, run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code, str(ROOT / "src"), str(ROOT / "scripts/prepare_spreadsheetbench.py"),
             "--dataset-root", str(self.data), "--output-dir", str(self.output)],
            cwd=self.work, capture_output=True, text=True, check=True,
        )
        self.assertIn("Generated 3 tasks", result.stdout)
        manifest = json.loads((self.output / "conversion_manifest.json").read_text())
        self.assertEqual(manifest["excluded_count"], 24)
        self.assertEqual(len({t["name"] for t in manifest["tasks"]}), 3)
        image = manifest["shared_environment"]["docker_image"]
        self.assertEqual(len(list(self.output.rglob("Dockerfile"))), 1)
        self.assertEqual(len(list(self.output.rglob("wheels"))), 1)
        for task in manifest["tasks"]:
            root = self.output / task["directory"]
            config = json.loads((root / "tests/config.json").read_text())
            category = config["category"]
            original = json.loads((self.data / category / "dataset.json").read_text())[0]
            self.assertEqual(config["record"], original)
            self.assertTrue((root / "instruction.md").read_text().startswith(original["instruction"]))
            self.assertEqual(hashlib.sha256((root / "environment/input.xlsx").read_bytes()).hexdigest(), task["input_sha256"])
            self.assertEqual(hashlib.sha256((root / "tests/reference/golden.xlsx").read_bytes()).hexdigest(), task["golden_sha256"])
            self.assertFalse((root / "environment/golden.xlsx").exists())
            self.assertFalse((root / "environment/Dockerfile").exists())
            self.assertEqual(tomllib.loads((root / "task.toml").read_text())["environment"]["docker_image"], image)
            compose = json.loads((root / "environment/docker-compose.yaml").read_text())
            service = compose["services"]["main"]
            self.assertNotIn("build", service)
            self.assertEqual(service["pull_policy"], "never")
            self.assertEqual(service["volumes"], [{"type": "bind", "source": "./input.xlsx", "target": f"/mnt/spreadsheet_data/{config['input_name']}", "read_only": True, "bind": {"create_host_path": False}}])
            self.assertEqual((root / "tests/evaluation.py").read_bytes(), (RESOURCES / "evaluation.py").read_bytes())
            self.assertEqual((root / "tests/grade.py").read_bytes(), (TEMPLATE / "tests/grade.py").read_bytes())

    def test_repeat_is_deterministic_and_output_is_protected(self):
        first = self.adapter().run()
        before = {str(p.relative_to(self.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in self.output.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            self.adapter().run()
        second = self.adapter(overwrite=True).run()
        after = {str(p.relative_to(self.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual(first, second)
        self.assertEqual(before, after)

    def test_filters_use_category_scoped_ids_and_reject_unknown_ids(self):
        manifest = self.adapter(task_ids=["Template/01_01"], limit=1).run()
        self.assertEqual([t["source_id"] for t in manifest["tasks"]], ["Template/01_01"])
        with self.assertRaises(ValueError):
            self.adapter(task_ids=["01_01"]).run()
        with self.assertRaises(ValueError):
            self.adapter(task_ids=["Visualization/Task 96"]).run()
        with self.assertRaises(ValueError):
            self.adapter(limit=0).run()

    def test_source_and_unowned_outputs_are_protected(self):
        self.output.mkdir()
        (self.output / "keep.txt").write_text("user file")
        with self.assertRaises(FileExistsError):
            self.adapter(overwrite=True).run()
        self.assertEqual((self.output / "keep.txt").read_text(), "user file")
        with self.assertRaises(ValueError):
            SpreadsheetBenchV2Adapter(self.data / "outputs", self.data).run()
        with self.assertRaises(ValueError):
            source_file(self.data / "Debugging", "../Template/dataset.json")

    def test_visualization_directory_is_not_a_transfer_requirement(self):
        shutil.rmtree(self.data / "Visualization")
        manifest = self.adapter().run()
        self.assertEqual(manifest["generated_count"], 3)
        self.assertEqual(manifest["excluded_count"], 0)

    def test_shared_image_does_not_depend_on_task_selection(self):
        full = self.adapter().run()
        single = self.adapter(overwrite=True, task_ids=["Debugging/09_02"]).run()
        self.assertEqual(full["shared_environment"], single["shared_environment"])
        custom = self.adapter(overwrite=True, docker_image="example.org/ssb:v1").run()
        self.assertEqual(custom["shared_environment"]["docker_image"], "example.org/ssb:v1")
        with self.assertRaises(ValueError):
            self.adapter(docker_image='image"\nbad')


if __name__ == "__main__":
    unittest.main()
