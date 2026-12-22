import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def compute_sigma_stats(std_out2: np.ndarray) -> Dict[str, float]:
    """
    Collapse PointAttN std_out2 tensor into per-point sigma statistics.
    Returns metrics in meters.
    """
    if std_out2 is None:
        return {}

    sigma = np.sqrt((std_out2 ** 2).mean(axis=1))
    if sigma.size == 0:
        return {}

    return {
        "mean": float(sigma.mean()),
        "median": float(np.median(sigma)),
        "p75": float(np.percentile(sigma, 75)),
        "p90": float(np.percentile(sigma, 90)),
        "max": float(sigma.max()),
        "min": float(sigma.min()),
        "count": int(sigma.size),
    }


class SigmaHistory:
    """
    Persists sigma statistics to disk and derives adaptive thresholds that
    separate low-occlusion (≤low_cov) from high-occlusion (≥high_cov) regimes.
    """

    def __init__(self, path: Path, low_cov: float = 0.05, high_cov: float = 0.35, max_entries: int = 512):
        self.path = Path(path)
        self.low_cov = low_cov
        self.high_cov = high_cov
        self.max_entries = max_entries
        self.entries: List[Dict[str, float]] = self._load()

    # ------------------------------------------------------------------ utils
    def _load(self) -> List[Dict[str, float]]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except Exception:
                return []
        return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2))

    # ------------------------------------------------------------------- API
    def record(self, leaf_coverage: float, stats: Dict[str, float]) -> Dict[str, float]:
        if not stats:
            return {}

        entry = {
            "leaf_coverage": float(leaf_coverage),
            "mean": float(stats.get("mean", 0.0)),
            "median": float(stats.get("median", 0.0)),
            "p75": float(stats.get("p75", 0.0)),
            "p90": float(stats.get("p90", 0.0)),
            "max": float(stats.get("max", 0.0)),
            "timestamp": time.time(),
        }
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]
        self._save()
        return entry

    def _summaries(self) -> Dict[str, Dict[str, float]]:
        low = [e for e in self.entries if e["leaf_coverage"] <= self.low_cov]
        high = [e for e in self.entries if e["leaf_coverage"] >= self.high_cov]

        def summarize(group: List[Dict[str, float]]) -> Dict[str, float]:
            if not group:
                return {"count": 0}
            means = [g["mean"] for g in group]
            return {
                "count": len(group),
                "mean": float(np.mean(means)),
                "max": float(np.max(means)),
                "min": float(np.min(means)),
            }

        return {"low": summarize(low), "high": summarize(high)}

    def derive_thresholds(
        self, guard: float = 0.001, default_global: float = 0.012
    ) -> Tuple[float, float, Dict[str, Dict[str, float]]]:
        """
        Pick thresholds midway between the best low-occlusion and worst high-occlusion
        measurements. guard keeps a small gap in meters.
        Returns (global_thresh, local_thresh, summary_dict).
        """
        summary = self._summaries()
        low = summary["low"]
        high = summary["high"]

        global_thresh = default_global
        low_max = low.get("max")
        high_min = high.get("min")

        if low["count"] and high["count"]:
            if high_min <= low_max:
                global_thresh = low_max + guard
            else:
                global_thresh = 0.5 * (low_max + high_min)
        elif low["count"]:
            global_thresh = low_max + guard
        elif high["count"]:
            global_thresh = max(high_min - guard, guard)

        # Use a slightly lower threshold for the local KNN filter to compensate
        # for localized spikes even when the global mean is acceptable.
        local_thresh = max(global_thresh * 0.8, guard)
        return global_thresh, local_thresh, summary
