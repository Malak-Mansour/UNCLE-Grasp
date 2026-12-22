#!/usr/bin/env python3
"""Generate a blank one-row-per-target schedule from the published protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "experiment_protocol_v3.json"
FIELDS = (
    "setting", "condition", "method", "trial_id", "target_id", "seed",
    "detected", "attempted", "success", "failure_reason",
)


def build_rows(protocol: dict, seed: int) -> list[dict[str, object]]:
    methods = {method["id"]: method for method in protocol["methods"]}
    rows = []

    def add_rows(setting: str, condition: str, method_id: str, trials: int, targets: int) -> None:
        for trial in range(1, trials + 1):
            for target in range(1, targets + 1):
                rows.append({
                    "setting": setting,
                    "condition": condition,
                    "method": method_id,
                    "trial_id": f"{setting}_{trial:02d}",
                    "target_id": f"strawberry_{target:02d}",
                    "seed": seed,
                    "detected": "",
                    "attempted": "",
                    "success": "",
                    "failure_reason": "",
                })

    for condition in protocol["conditions"]["synthetic"]:
        condition_id = f"alpha_{condition['alpha']:.1f}"
        for method_id, method in methods.items():
            if method["simulation"]:
                add_rows(
                    "simulation", condition_id, method_id,
                    protocol["trials"]["simulation_trials_per_condition_method"],
                    protocol["trials"]["simulation_targets_per_trial"],
                )

    physical_conditions = [
        *(f"alpha_{condition['alpha']:.1f}" for condition in protocol["conditions"]["synthetic"]),
        "real_leaf_approx_70pct",
    ]
    for condition_id in physical_conditions:
        for method_id in protocol["trials"]["physical_methods"]:
            add_rows(
                "physical", condition_id, method_id,
                protocol["trials"]["physical_trials_per_condition_method"],
                protocol["trials"]["physical_targets_per_trial"],
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination CSV for the blank evaluation schedule")
    parser.add_argument("--seed", type=int, default=0, help="new-run seed to place in the schedule; not claimed to match unpublished paper test seeds")
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows = build_rows(protocol, args.seed)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} blank target records to {output}")
    print("Do not use the generated schedule as results; fill from observed runs only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
