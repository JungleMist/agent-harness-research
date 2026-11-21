"""Reward-file contract, independent of Docker, Harbor and workbook packages."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from agent_research.benchmarks.adapters.spreadsheetbench_v2.adapter import TEMPLATE

GRADER = TEMPLATE / "tests/grade.py"
spec = importlib.util.spec_from_file_location("reward_grader", GRADER)
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)


class RewardTests(unittest.TestCase):
    def test_partial_scores_and_binary_outcome_are_preserved(self):
        for accuracy, regression, modification in ((0.0, 0.9568, 0.3699), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)):
            with self.subTest(accuracy=accuracy), tempfile.TemporaryDirectory() as directory:
                logs = Path(directory)
                (logs / "reward.txt").write_text("1\n")
                (logs / "reward.json").write_text('{"reward": 1}')
                result = dict(accuracy=accuracy, regression_accuracy=regression,
                              modification_accuracy=modification, missing_output=False)
                with patch.object(grader, "grade", return_value=result), patch.object(sys, "argv", ["grade.py", "--log-dir", directory]):
                    grader.main()
                self.assertEqual(json.loads((logs / "reward.json").read_text()), {
                    "reward": accuracy, "regression_accuracy": regression,
                    "modification_accuracy": modification})
                self.assertEqual(json.loads((logs / "result.json").read_text()), result)
                self.assertFalse((logs / "reward.txt").exists())

    def test_infrastructure_failure_removes_both_stale_reward_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            logs = Path(directory)
            for name in ("reward.txt", "reward.json"):
                (logs / name).write_text("1")
            with patch.object(grader, "grade", side_effect=RuntimeError("recalculation failed")), patch.object(sys, "argv", ["grade.py", "--log-dir", directory]):
                with self.assertRaisesRegex(RuntimeError, "recalculation failed"):
                    grader.main()
            self.assertFalse((logs / "reward.txt").exists())
            self.assertFalse((logs / "reward.json").exists())
            self.assertIn("verifier_error", json.loads((logs / "result.json").read_text()))


class FakeEvaluator:
    """Stands in for evaluation.py: scores 1 when the output exists, else reports it missing."""

    def __init__(self):
        self.seen = []

    def process_single_item(self, record, dataset, outputs, calls, category):
        output = Path(outputs) / f"{record['id']}_output.xlsx"
        self.seen.append(output.read_bytes() if output.exists() else None)
        if not output.exists():
            return dict(id=record["id"], error_message="output file not exist", regression_accuracy=0.0,
                        modification_accuracy=0.0, accuracy=0.0, interaction_turns=None), True
        return dict(id=record["id"], error_message="", regression_accuracy=1.0,
                    modification_accuracy=1.0, accuracy=1.0, interaction_turns=None), False


class OutputValidityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.fixtures, self.delivered = root / "tests", root / "output"
        (self.fixtures / "reference").mkdir(parents=True)
        self.delivered.mkdir()
        (self.fixtures / "config.json").write_text(json.dumps(
            {"record": {"id": "01_01"}, "input_name": "01_01_input.xlsx", "category": "Financial_Model"}))
        for name in ("01_01_input.xlsx", "golden.xlsx"):
            self.workbook(self.fixtures / "reference" / name)
        self.evaluator = FakeEvaluator()
        self.enterContext(patch.object(grader, "FIXTURES", self.fixtures))
        self.enterContext(patch.object(grader, "load_module", return_value=self.evaluator))

    @staticmethod
    def workbook(path, parts=("[Content_Types].xml", "xl/workbook.xml")):
        from zipfile import ZipFile
        with ZipFile(path, "w") as archive:
            for part in parts:
                archive.writestr(part, "<x/>")

    def test_partial_package_from_failed_save_scores_zero_without_recalculation(self):
        # Mirrors a failed openpyxl save: a valid zip lacking workbook parts.
        self.workbook(self.delivered / "01_01_output.xlsx", parts=("docProps/app.xml", "xl/theme/theme1.xml"))
        with patch.object(grader, "recalculate") as recalculate:
            result = grader.grade(self.delivered)
        recalculate.assert_not_called()
        self.assertEqual(self.evaluator.seen, [None])
        self.assertEqual((result["accuracy"], result["missing_output"], result["invalid_output"]), (0.0, False, True))
        self.assertIn("xlsx package", result["error_message"])

    def test_output_libreoffice_cannot_open_scores_zero(self):
        self.workbook(self.delivered / "01_01_output.xlsx")
        with patch.object(grader, "recalculate", side_effect=lambda paths: [paths[-1]]):
            result = grader.grade(self.delivered)
        self.assertEqual(self.evaluator.seen, [None])
        self.assertEqual((result["accuracy"], result["missing_output"], result["invalid_output"]), (0.0, False, True))
        self.assertIn("LibreOffice", result["error_message"])

    def test_reference_recalculation_failure_remains_infrastructure_error(self):
        self.workbook(self.delivered / "01_01_output.xlsx")
        with patch.object(grader, "recalculate", side_effect=lambda paths: [paths[1]]):
            with self.assertRaisesRegex(RuntimeError, "golden.xlsx"):
                grader.grade(self.delivered)

    def test_valid_and_missing_outputs_keep_evaluator_results(self):
        with patch.object(grader, "recalculate", return_value=[]) as recalculate:
            missing = grader.grade(self.delivered)
            self.workbook(self.delivered / "01_01_output.xlsx")
            valid = grader.grade(self.delivered)
        self.assertEqual(recalculate.call_count, 1)
        self.assertEqual((missing["missing_output"], missing["invalid_output"]), (True, False))
        self.assertEqual((valid["accuracy"], valid["invalid_output"]), (1.0, False))


if __name__ == "__main__":
    unittest.main()
