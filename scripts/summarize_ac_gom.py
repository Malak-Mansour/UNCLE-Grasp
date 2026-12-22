#!/usr/bin/env python3
"""Summarize AC-GOM collector CSVs without conflating them with paper metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {"success"}
BOOLEAN_COLUMNS = ("success", "planning_success", "executed", "collision", "neighbor_collision")


def parse_flag(value: str, column: str, row_number: int) -> int | None:
    value = value.strip().lower()
    if not value:
        return None
    if value in {"1", "true", "yes"}:
        return 1
    if value in {"0", "false", "no"}:
        return 0
    raise ValueError(f"row {row_number}: invalid {column} value {value!r}; expected 0/1 or true/false")


def summarize_csv(path: Path) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path}: missing required column(s): {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            collection_id = (row.get("collection_id") or "").strip() or "(unspecified)"
            group = groups.setdefault(collection_id, {
                "collection_id": collection_id,
                "recorded_grasp_rows": 0,
                "successful_rows": 0,
                "planning_success_rows": 0,
                "executed_rows": 0,
                "collision_rows": 0,
                "neighbor_collision_rows": 0,
                "failure_reasons": Counter(),
            })
            flags = {
                column: parse_flag(row.get(column) or "", column, row_number)
                for column in BOOLEAN_COLUMNS
                if column in columns
            }
            success = flags["success"]
            if success is None:
                raise ValueError(f"{path}: row {row_number}: success is empty")

            group["recorded_grasp_rows"] += 1
            group["successful_rows"] += success
            for column, output_key in (
                ("planning_success", "planning_success_rows"),
                ("executed", "executed_rows"),
                ("collision", "collision_rows"),
                ("neighbor_collision", "neighbor_collision_rows"),
            ):
                group[output_key] += flags.get(column) or 0
            reason = (row.get("failure_reason") or "").strip()
            if reason:
                group["failure_reasons"][reason] += 1

    if not groups:
        raise ValueError(f"{path}: no data rows found")

    def finalize(group: dict[str, Any]) -> dict[str, Any]:
        count = group["recorded_grasp_rows"]
        result = dict(group)
        result["success_fraction_of_recorded_rows"] = group["successful_rows"] / count if count else None
        result["failure_reasons"] = dict(sorted(group["failure_reasons"].items()))
        return result

    rows = [finalize(groups[key]) for key in sorted(groups)]
    total = {
        "collection_id": "ALL",
        "recorded_grasp_rows": sum(row["recorded_grasp_rows"] for row in rows),
        "successful_rows": sum(row["successful_rows"] for row in rows),
        "planning_success_rows": sum(row["planning_success_rows"] for row in rows),
        "executed_rows": sum(row["executed_rows"] for row in rows),
        "collision_rows": sum(row["collision_rows"] for row in rows),
        "neighbor_collision_rows": sum(row["neighbor_collision_rows"] for row in rows),
        "failure_reasons": dict(sorted(sum_counters(row["failure_reasons"] for row in rows).items())),
    }
    total = finalize(total)
    return {"input": str(path), "collections": rows, "total": total}


def sum_counters(counters):
    total: Counter[str] = Counter()
    for counter in counters:
        total.update(counter)
    return total


def print_report(report: dict[str, Any]) -> None:
    print(f"CSV: {report['input']}")
    print("These are rates over recorded grasp rows, not paper benchmark metrics.")
    print("collection_id, rows, successful, success_fraction, planning_success, executed, collisions, neighbor_collisions")
    for item in [*report["collections"], report["total"]]:
        fraction = item["success_fraction_of_recorded_rows"]
        fraction_text = "n/a" if fraction is None else f"{fraction:.3f}"
        print(
            f"{item['collection_id']}, {item['recorded_grasp_rows']}, {item['successful_rows']}, "
            f"{fraction_text}, {item['planning_success_rows']}, {item['executed_rows']}, "
            f"{item['collision_rows']}, {item['neighbor_collision_rows']}"
        )
        for reason, count in item["failure_reasons"].items():
            print(f"  failure_reason[{reason}]: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="AC-GOM collector CSV to summarize")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()

    try:
        report = summarize_csv(args.csv)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
