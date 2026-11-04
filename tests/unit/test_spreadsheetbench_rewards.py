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


if __name__ == "__main__":
    unittest.main()
