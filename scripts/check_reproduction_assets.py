#!/usr/bin/env python3
"""Preflight external assets needed by UNCLE-Grasp; does not download assets."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def first_existing_dir(*paths: Path) -> Path | None:
    return next((path for path in paths if path.is_dir()), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--content-root",
        type=Path,
        default=Path(os.environ.get("UNCLE_CONTENT_ROOT", REPO_ROOT.parent / "content")),
        help="directory containing script/run_sim.py and 5_strawberries_0.0.usda",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("UNCERTAINTY_GRASPING_ROOT", "")) if os.environ.get("UNCERTAINTY_GRASPING_ROOT") else None,
        help="external Uncertainty_aware_grasping checkout (or set UNCERTAINTY_GRASPING_ROOT)",
    )
    parser.add_argument(
        "--isaac-root",
        type=Path,
        default=Path(os.environ.get("ISAACSIM_ROOT", "")) if os.environ.get("ISAACSIM_ROOT") else None,
        help="Isaac Sim installation (or set ISAACSIM_ROOT)",
    )
    parser.add_argument("--skip-sim", action="store_true", help="skip scene and Isaac Sim checks")
    parser.add_argument("--skip-models", action="store_true", help="skip external model checks")
    args = parser.parse_args()

    checks: list[tuple[str, Path, bool]] = [
        (
            "SAM 2 checkpoint",
            REPO_ROOT / "src" / "strawberry_detector" / "resource" / "sam2_hiera_small.pt",
            True,
        ),
        (
            "YOLO checkpoint",
            REPO_ROOT / "src" / "strawberry_detector" / "resource" / "yolo_model.pt",
            True,
        ),
    ]

    if not args.skip_sim:
        checks.extend([
            ("Isaac scene runner", args.content_root / "script" / "run_sim.py", True),
            ("Isaac scene", args.content_root / "5_strawberries_0.0.usda", True),
        ])
        if args.isaac_root is None:
            print("MISSING Isaac Sim root: set ISAACSIM_ROOT or pass --isaac-root", file=sys.stderr)
        else:
            checks.append(("Isaac Sim launcher", args.isaac_root / "python.sh", True))

    if not args.skip_models:
        if args.model_root is None:
            print("MISSING external model checkout: set UNCERTAINTY_GRASPING_ROOT", file=sys.stderr)
        else:
            root = args.model_root.expanduser().resolve()
            pointattn = first_existing_dir(
                root / "PointAttN_Modified_uncertainty",
                root / "PointAttN-Modified_uncertainty",
            )
            contact = root / "contact_graspnet_pytorch" / "contact_graspnet_pytorch"
            if pointattn is None:
                print(f"MISSING PointAttN source under {root}", file=sys.stderr)
            else:
                checks.extend([
                    ("PointAttN config", pointattn / "cfgs" / "PointAttN.yaml", True),
                    ("PointAttN inference module", pointattn / "test_pcn_MC.py", True),
                ])
                selection_mode = os.environ.get("UNCLE_GRASP_SELECTION_MODE", "dropout").strip().lower()
                default_completion = pointattn / "log" / (
                    "PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth"
                    if selection_mode in {"dropout", "ville"} else
                    "PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn/best_cd_t_coarse_network.pth"
                )
                completion = Path(os.environ.get("UNCLE_COMPLETION_CKPT", str(default_completion))).expanduser()
                if os.environ.get("UNCLE_USE_COMPLETION", "true").strip().lower() not in {"0", "false", "no", "off"}:
                    checks.append(("PointAttN checkpoint", completion, True))

            checks.extend([
                ("Contact-GraspNet inference module", contact / "inference.py", True),
                ("Contact-GraspNet config module", contact / "config_utils.py", True),
            ])
            default_contact_ckpt = contact / "checkpoints" / "contact_graspnet"
            contact_ckpt = Path(
                os.environ.get("CONTACT_GRASPNET_CKPT_DIR", str(default_contact_ckpt))
            ).expanduser()
            checks.append(("Contact-GraspNet checkpoint", contact_ckpt / "checkpoints" / "model.pt", True))

    missing = 0
    for label, path, required_file in checks:
        exists = path.is_file() if required_file else path.exists()
        print(f"{'OK     ' if exists else 'MISSING'} {label}: {path}")
        missing += not exists

    if missing:
        print(
            f"\nPreflight failed: {missing} required asset(s) are missing. "
            "See docs/REPRODUCING_RESULTS.md; this command validates paths but does not fetch files.",
            file=sys.stderr,
        )
        return 1
    print("\nAll requested asset paths are present. This does not certify software-version or result reproducibility.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
