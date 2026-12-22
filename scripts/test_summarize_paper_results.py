from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("summarize_paper_results.py")
SPEC = importlib.util.spec_from_file_location("summarize_paper_results", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PaperResultSummaryTests(unittest.TestCase):
    def test_trial_mean_rates_and_sample_standard_deviation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "setting,condition,method,trial_id,target_id,attempted,success\n"
                "sim,87%,uncle,t1,a,1,1\n"
                "sim,87%,uncle,t1,b,0,0\n"
                "sim,87%,uncle,t2,a,1,0\n"
                "sim,87%,uncle,t2,b,1,1\n",
                encoding="utf-8",
            )
            (result,) = MODULE.summarize(path)
            self.assertEqual(result["n_trials"], 2)
            self.assertAlmostEqual(result["success_over_attempts_mean"], 0.75)
            self.assertAlmostEqual(result["attempt_rate_mean"], 0.75)
            self.assertAlmostEqual(result["overall_success_mean"], 0.5)
            self.assertAlmostEqual(result["overall_success_sd"], 0.0)

    def test_rejects_successful_abstention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text(
                "setting,condition,method,trial_id,target_id,attempted,success\n"
                "sim,0%,uncle,t1,a,0,1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "success=1 requires attempted=1"):
                MODULE.summarize(path)

    def test_rejects_duplicate_targets_in_a_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text(
                "setting,condition,method,trial_id,target_id,attempted,success\n"
                "sim,0%,uncle,t1,a,1,1\n"
                "sim,0%,uncle,t1,a,0,0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate target"):
                MODULE.summarize(path)

    def test_schedule_validation_rejects_missing_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schedule = root / "schedule.csv"
            actual = root / "actual.csv"
            header = "setting,condition,method,trial_id,target_id,seed,detected,attempted,success,failure_reason\n"
            schedule.write_text(header + "sim,0%,uncle,t1,a,42,,,,\nsim,0%,uncle,t1,b,42,,,,\n", encoding="utf-8")
            actual.write_text(
                "setting,condition,method,trial_id,target_id,attempted,success\n"
                "sim,0%,uncle,t1,a,1,1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing 1 scheduled target"):
                MODULE.validate_against_schedule(actual, schedule)


if __name__ == "__main__":
    unittest.main()
