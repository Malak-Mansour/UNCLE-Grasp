#!/usr/bin/env python3
"""Verify external files against docs/ASSET_CHECKSUMS.sha256."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKSUMS = REPO_ROOT / "docs" / "ASSET_CHECKSUMS.sha256"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksums(path: Path) -> list[tuple[str, str]]:
    entries = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{path}:{line_number}: expected '<64-char sha256>  <relative path>'")
        entries.append((parts[0].lower(), parts[1].lstrip("*")))
    if not entries:
        raise ValueError(f"No file checksums found in {path}")
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS, help="checksum manifest")
    parser.add_argument("--content-root", type=Path, default=REPO_ROOT.parent / "content", help="external simulation content root")
    parser.add_argument("--model-root", type=Path, default=None, help="external model root; defaults to UNCERTAINTY_GRASPING_ROOT")
    args = parser.parse_args()

    content_root = args.content_root.expanduser().resolve()
    model_value = args.model_root or (Path(os.environ["UNCERTAINTY_GRASPING_ROOT"]) if os.environ.get("UNCERTAINTY_GRASPING_ROOT") else None)
    model_root = model_value.expanduser().resolve() if model_value else None
    failed = False
    try:
        entries = parse_checksums(args.checksums)
        for expected, relative in entries:
            if relative.startswith("content/"):
                root, suffix = content_root, relative.removeprefix("content/")
            elif relative.startswith(("PointAttN_Modified_uncertainty/", "contact_graspnet_pytorch/")):
                if model_root is None:
                    print(f"MISSING model root for {relative}; set UNCERTAINTY_GRASPING_ROOT", file=sys.stderr)
                    failed = True
                    continue
                root, suffix = model_root, relative
            elif relative.startswith("src/"):
                root, suffix = REPO_ROOT, relative
            elif relative == "sam2_hiera_small.pt":
                pointattn_candidates = [
                    model_root / "PointAttN_Modified_uncertainty" / relative,
                    model_root / "PointAttN-Modified_uncertainty" / relative,
                ] if model_root else []
                file_path = next((candidate for candidate in pointattn_candidates if candidate.is_file()), None)
                if file_path is None:
                    print(f"MISSING model root for {relative}; set UNCERTAINTY_GRASPING_ROOT", file=sys.stderr)
                    failed = True
                    continue
                actual = digest_file(file_path)
                if actual != expected:
                    print(f"MISMATCH {file_path}\n  expected {expected}\n  actual   {actual}")
                    failed = True
                else:
                    print(f"OK {file_path}")
                continue
            else:
                print(f"Unsupported checksum path root: {relative}", file=sys.stderr)
                failed = True
                continue

            file_path = root / suffix
            if not file_path.is_file():
                print(f"MISSING {file_path}")
                failed = True
                continue
            actual = digest_file(file_path)
            if actual != expected:
                print(f"MISMATCH {file_path}\n  expected {expected}\n  actual   {actual}")
                failed = True
            else:
                print(f"OK {file_path}")
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if failed:
        return 1
    print("All listed assets match their SHA-256 checksums.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
