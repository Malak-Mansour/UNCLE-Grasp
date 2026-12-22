#!/usr/bin/env python3
"""Write a machine-readable environment and asset manifest for a run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_KEYS = (
    "ISAACSIM_ROOT",
    "UNCLE_CONTENT_ROOT",
    "UNCERTAINTY_GRASPING_ROOT",
    "UNCLE_POINTATTN_ROOT",
    "UNCLE_CONTACT_GRASPNET_ROOT",
    "UNCLE_COMPLETION_CKPT",
    "CONTACT_GRASPNET_CKPT_DIR",
    "UNCLE_GRASP_SELECTION_MODE",
    "UNCLE_COMPLETION_MODEL",
    "UNCLE_USE_COMPLETION",
    "UNCLE_USE_GRASPNET",
    "UNCLE_DROPOUT_USE_OPTIMIZATION",
    "UNCLE_LEAF_COVERAGE",
    "UNCLE_LEAF_THICKNESS",
    "UNCLE_MC_SAMPLES",
    "UNCLE_RANDOM_SEED",
    "UNCLE_DOMAIN",
    "UNCLE_GLOBAL_UNCERTAINTY_THRESHOLD",
    "UNCLE_LOCAL_UNCERTAINTY_THRESHOLD",
    "TORCH_CUDA_ARCH_LIST",
)


def git_info(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_dir():
        return None
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        return {"path": str(path), "revision": revision, "dirty_file_count": len(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"path": str(path), "revision": None, "dirty_file_count": None}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_info(label: str, path: Path, hash_assets: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"name": label, "path": str(path), "exists": path.is_file()}
    if path.is_file():
        result["size_bytes"] = path.stat().st_size
        if hash_assets:
            result["sha256"] = sha256(path)
    return result


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="manifest JSON path")
    parser.add_argument(
        "--hash-assets",
        action="store_true",
        help="SHA-256 hash asset files (can take several minutes for the USD scene)",
    )
    args = parser.parse_args()

    content_root = Path(os.environ.get("UNCLE_CONTENT_ROOT", REPO_ROOT.parent / "content")).expanduser().resolve()
    model_root_raw = os.environ.get("UNCERTAINTY_GRASPING_ROOT")
    model_root = Path(model_root_raw).expanduser().resolve() if model_root_raw else None
    pointattn_root = None
    if model_root:
        pointattn_root = next((p for p in (
            Path(os.environ.get("UNCLE_POINTATTN_ROOT", model_root / "PointAttN_Modified_uncertainty")),
            model_root / "PointAttN-Modified_uncertainty",
        ) if p.is_dir()), None)
    contact_root = Path(
        os.environ.get(
            "UNCLE_CONTACT_GRASPNET_ROOT",
            str(model_root / "contact_graspnet_pytorch" / "contact_graspnet_pytorch") if model_root else "",
        )
    ).expanduser() if model_root else None

    grasp_mode = os.environ.get("UNCLE_GRASP_SELECTION_MODE", "dropout").strip().lower()
    completion_default = None
    if pointattn_root:
        completion_default = pointattn_root / "log" / (
            "PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth"
            if grasp_mode in {"dropout", "ville"} else
            "PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn/best_cd_t_coarse_network.pth"
        )
    completion_ckpt = Path(os.environ.get("UNCLE_COMPLETION_CKPT", str(completion_default or ""))).expanduser()
    contact_default = contact_root / "checkpoints" / "contact_graspnet" / "checkpoints" / "model.pt" if contact_root else None
    contact_ckpt_dir = Path(os.environ.get("CONTACT_GRASPNET_CKPT_DIR", str(contact_root / "checkpoints" / "contact_graspnet" if contact_root else ""))).expanduser()
    contact_ckpt = contact_ckpt_dir / "checkpoints" / "model.pt"

    asset_paths = [
        ("isaac_scene", content_root / "5_strawberries_0.0.usda"),
        ("isaac_scene_runner", content_root / "script" / "run_sim.py"),
        ("sam2_checkpoint", REPO_ROOT / "src" / "strawberry_detector" / "resource" / "sam2_hiera_small.pt"),
        ("yolo_checkpoint", REPO_ROOT / "src" / "strawberry_detector" / "resource" / "yolo_model.pt"),
    ]
    if completion_default is not None and os.environ.get("UNCLE_USE_COMPLETION", "true").strip().lower() not in {"0", "false", "no", "off"}:
        asset_paths.append(("pointattn_checkpoint", completion_ckpt))
    if contact_default is not None and os.environ.get("UNCLE_USE_GRASPNET", "true").strip().lower() not in {"0", "false", "no", "off"}:
        asset_paths.append(("contact_graspnet_checkpoint", contact_ckpt))

    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        gpu = []

    environment = {key: os.environ[key] for key in ENV_KEYS if key in os.environ}
    domain = environment.get("UNCLE_DOMAIN", "simulation").lower()
    default_threshold = "0.01" if domain == "simulation" else "0.0037"
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository": git_info(REPO_ROOT),
        "external_model_repository": git_info(model_root),
        "external_components": {
            "pointattn": git_info(pointattn_root),
            "contact_graspnet": git_info(contact_root),
        },
        "collection": {
            "runner": "run_ac_gom_dataset.sh",
            "target_level_outcomes_logged": False,
            "uses_lcb_attempt_abstain_policy": False,
            "warning": "AC-GOM collector logs grasp-execution rows and must not be used as paper target-level benchmark data.",
        },
        "platform": {
            "system": platform.platform(),
            "python": sys.version,
            "gpu_and_driver": gpu,
            "python_distributions": {
                name: package_version(name)
                for name in ("torch", "torchvision", "numpy", "scipy", "open3d", "ultralytics", "segment-anything-2")
            },
        },
        "environment": environment,
        "effective_experiment_config": {
            "grasp_selection_mode": environment.get("UNCLE_GRASP_SELECTION_MODE", "dropout"),
            "completion_model": environment.get(
                "UNCLE_COMPLETION_MODEL",
                "PointAttN_baseline_cd_matching_f1_MC" if grasp_mode in {"dropout", "ville"}
                else "PointAttN_baseline_cd_matching_f1",
            ),
            "completion_enabled": environment.get("UNCLE_USE_COMPLETION", "true"),
            "graspnet_enabled": environment.get("UNCLE_USE_GRASPNET", "true"),
            "mc_samples": environment.get("UNCLE_MC_SAMPLES", "20"),
            "random_seed": environment.get("UNCLE_RANDOM_SEED", "0"),
            "domain": domain,
            "synthetic_leaf_alpha": environment.get("UNCLE_LEAF_COVERAGE", "0.3"),
            "global_uncertainty_threshold": environment.get("UNCLE_GLOBAL_UNCERTAINTY_THRESHOLD", default_threshold),
            "local_uncertainty_threshold": environment.get("UNCLE_LOCAL_UNCERTAINTY_THRESHOLD", default_threshold),
            "dropout_optimization": environment.get("UNCLE_DROPOUT_USE_OPTIMIZATION", "true"),
        },
        "assets": [asset_info(name, path, args.hash_assets) for name, path in asset_paths],
    }

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Run manifest written: {output}")
    if args.hash_assets:
        print("Asset checksums included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
