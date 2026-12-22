#!/usr/bin/env python3
"""Aggregate target-level benchmark logs into trial-mean success metrics.

Input CSV columns: setting,condition,method,trial_id,target_id,attempted,success.
Every evaluated strawberry target must have exactly one row, including misses
and abstentions. See docs/REPRODUCING_RESULTS.md before interpreting results.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


REQUIRED = ("setting", "condition", "method", "trial_id", "target_id", "attempted", "success")
GROUP_COLUMNS = ("setting", "condition", "method")


def parse_binary(value: str, column: str, row_number: int) -> int:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return 1
    if normalized in {"0", "false", "no"}:
        return 0
    raise ValueError(f"row {row_number}: {column} must be 0/1 or true/false, got {value!r}")


def summarize(path: Path) -> list[dict[str, Any]]:
    trials: dict[tuple[str, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in REQUIRED if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing required column(s): {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            keys = tuple((row.get(column) or "").strip() for column in (*GROUP_COLUMNS, "trial_id", "target_id"))
            if any(not value for value in keys):
                raise ValueError(f"row {row_number}: setting, condition, method, trial_id, and target_id are required")
            group_key, trial_id, target_id = keys[:3], keys[3], keys[4]
            trial = trials[group_key].setdefault(trial_id, {"targets": {}, "attempted": 0, "successes": 0})
            if target_id in trial["targets"]:
                raise ValueError(f"row {row_number}: duplicate target {target_id!r} in trial {trial_id!r}")

            attempted = parse_binary(row["attempted"], "attempted", row_number)
            success = parse_binary(row["success"], "success", row_number)
            if success and not attempted:
                raise ValueError(f"row {row_number}: success=1 requires attempted=1")
            trial["targets"][target_id] = (attempted, success)
            trial["attempted"] += attempted
            trial["successes"] += success

    if not trials:
        raise ValueError("input contains no target records")

    report: list[dict[str, Any]] = []
    for group_key in sorted(trials):
        trial_rows = []
        for trial_id, trial in sorted(trials[group_key].items()):
            target_count = len(trial["targets"])
            attempted = trial["attempted"]
            successes = trial["successes"]
            trial_rows.append({
                "trial_id": trial_id,
                "targets": target_count,
                "attempted": attempted,
                "successes": successes,
                "success_over_attempts": successes / attempted if attempted else None,
                "attempt_rate": attempted / target_count,
                "overall_success": successes / target_count,
            })

        result: dict[str, Any] = dict(zip(GROUP_COLUMNS, group_key))
        result.update({
            "n_trials": len(trial_rows),
            "n_targets": sum(row["targets"] for row in trial_rows),
            "n_attempted": sum(row["attempted"] for row in trial_rows),
            "n_successes": sum(row["successes"] for row in trial_rows),
            "per_trial": trial_rows,
        })
        for metric in ("success_over_attempts", "attempt_rate", "overall_success"):
            values = [row[metric] for row in trial_rows if row[metric] is not None]
            result[f"{metric}_mean"] = statistics.mean(values) if values else None
            result[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        report.append(result)
    return report


def validate_against_schedule(results_path: Path, schedule_path: Path) -> None:
    """Require exact one-row-per-target coverage when a generated schedule is supplied."""
    def load_keys(path: Path) -> set[tuple[str, ...]]:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = (*GROUP_COLUMNS, "trial_id", "target_id")
            missing_columns = [column for column in required if column not in (reader.fieldnames or [])]
            if missing_columns:
                raise ValueError(f"{path}: missing required column(s): {', '.join(missing_columns)}")
            keys: set[tuple[str, ...]] = set()
            is_schedule = "attempted" not in (reader.fieldnames or [])
            for row_number, row in enumerate(reader, start=2):
                key = tuple((row.get(column) or "").strip() for column in required)
                if any(not item for item in key):
                    raise ValueError(f"{path}: row {row_number}: schedule identity fields must be nonempty")
                if key in keys:
                    raise ValueError(f"{path}: row {row_number}: duplicate scheduled target {key}")
                if is_schedule:
                    seed = (row.get("seed") or "").strip()
                    if seed:
                        key = (*key, seed)
                keys.add(key)
            return keys

    expected = load_keys(schedule_path)
    observed = load_keys(results_path)
    # Seeds annotate the expected new-run roster; the results CSV schema does
    # not require a seed field for legacy data. Compare target identity fields.
    expected = {key[:5] for key in expected}
    missing = expected - observed
    unexpected = observed - expected
    if missing or unexpected:
        examples = []
        if missing:
            examples.append(f"missing {len(missing)} scheduled target row(s), e.g. {sorted(missing)[:3]}")
        if unexpected:
            examples.append(f"found {len(unexpected)} unexpected target row(s), e.g. {sorted(unexpected)[:3]}")
        raise ValueError("benchmark input does not match schedule: " + "; ".join(examples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="one-row-per-target benchmark CSV")
    parser.add_argument("--json", action="store_true", help="emit complete per-trial and aggregate metrics as JSON")
    parser.add_argument("--schedule", type=Path, help="optional blank schedule CSV; require exact expected target coverage")
    args = parser.parse_args()

    try:
        if args.schedule:
            validate_against_schedule(args.csv, args.schedule)
        results = summarize(args.csv)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    fields = [
        *GROUP_COLUMNS,
        "n_trials", "n_targets", "n_attempted", "n_successes",
        "success_over_attempts_mean", "success_over_attempts_sd",
        "attempt_rate_mean", "attempt_rate_sd",
        "overall_success_mean", "overall_success_sd",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
