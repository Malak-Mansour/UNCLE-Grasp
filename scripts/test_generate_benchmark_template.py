from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("generate_benchmark_template.py")
SPEC = importlib.util.spec_from_file_location("generate_benchmark_template", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BenchmarkScheduleTests(unittest.TestCase):
    def test_protocol_schedule_counts_and_blank_outcomes(self):
        protocol = __import__("json").loads(MODULE.PROTOCOL.read_text(encoding="utf-8"))
        expected_sim = (
            len(protocol["conditions"]["synthetic"])
            * len([method for method in protocol["methods"] if method["simulation"]])
            * protocol["trials"]["simulation_trials_per_condition_method"]
            * protocol["trials"]["simulation_targets_per_trial"]
        )
        expected_physical = (
            6
            * len(protocol["trials"]["physical_methods"])
            * protocol["trials"]["physical_trials_per_condition_method"]
            * protocol["trials"]["physical_targets_per_trial"]
        )
        self.assertEqual(expected_sim, 1500)
        self.assertEqual(expected_physical, 360)
        rows = MODULE.build_rows(protocol, seed=123)
        self.assertEqual(len(rows), expected_sim + expected_physical)
        self.assertEqual(sum(row["setting"] == "simulation" for row in rows), expected_sim)
        self.assertEqual(sum(row["setting"] == "physical" for row in rows), expected_physical)
        self.assertTrue(all(row["attempted"] == "" and row["success"] == "" for row in rows))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "schedule.csv"
            with output.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=MODULE.FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with output.open(newline="") as handle:
                loaded = list(csv.DictReader(handle))
            self.assertEqual(len(loaded), expected_sim + expected_physical)
            self.assertTrue(all(not row["attempted"] and not row["success"] for row in loaded))


if __name__ == "__main__":
    unittest.main()
