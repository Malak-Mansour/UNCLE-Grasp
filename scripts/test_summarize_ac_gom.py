from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("summarize_ac_gom.py")
SPEC = importlib.util.spec_from_file_location("summarize_ac_gom", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AcGomSummaryTests(unittest.TestCase):
    def test_summarizes_recorded_execution_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            path.write_text(
                "collection_id,success,planning_success,executed,collision,neighbor_collision,failure_reason\n"
                "c1,1,1,1,0,0,\n"
                "c1,0,0,0,1,0,pre_grasp_failed\n",
                encoding="utf-8",
            )
            report = MODULE.summarize_csv(path)
            self.assertEqual(report["total"]["recorded_grasp_rows"], 2)
            self.assertEqual(report["total"]["successful_rows"], 1)
            self.assertEqual(report["total"]["failure_reasons"], {"pre_grasp_failed": 1})


if __name__ == "__main__":
    unittest.main()
