# Reference environment and limitations

This file records the environment observed during repository maintenance. It is a **reference configuration, not a fully locked or independently validated clean-machine recipe**. The project still needs a container/lock and a successful end-to-end rerun before claiming portability.

## Observed workstation

- OS target in the guides: Ubuntu 22.04; ROS 2 Humble.
- GPU: NVIDIA GeForce RTX 5080; driver 580.196.11 (observed 2026-12-22).
- Isaac Sim installation: local directory `~/isaacsim_6.0.0`; its launcher reported `6.0.0-rc.59` during inspection. The installation's Warp runtime reported CUDA Toolkit 12.9. This RC build/version is not an immutable public dependency artifact.
- Model repository currently observed at commit `cd3f2e18b54c3399a447cbc476eff36eee0366d7` (working tree has a large number of local deletions/changes; use a clean, authorized checkout rather than assuming this revision is a release).
- Nested Contact-GraspNet subtree reported the same git revision because it is contained within the external repository working tree; its `*.pt` files are ignored/untracked.
- This UNCLE-Grasp checkout was at `7094c3b89475fd8531f6ca9f1f82723ba59b527e` before the current pending changes.
- External requirements file lists torch 2.5.1, torchvision 0.20.1, NumPy 1.24.2, SciPy 1.11.2, and Open3D 0.19.0. These are declarations from that file, not proof every dependency is installed or compatible in a fresh ROS environment.

## Important ROS / Isaac Python compatibility warning

On this workstation, Isaac Sim 6.0.0-rc.59 reported that it could not import the system ROS 2 Humble `rclpy` extension: Isaac's Python was 3.12 while the installed Humble extension was built for Python 3.10. The Isaac ROS 2 bridge may need its bundled ROS libraries and the recommended `ROS_DISTRO`, `RMW_IMPLEMENTATION`, and library-path settings, or a supported Isaac/ROS version pairing. A successful `colcon build` does not verify ROS topics cross the Isaac Sim bridge. Confirm `/clock`, camera topics, TF, and `/joint_states` before experiments.

## Reproduce/record the actual environment

The AC-GOM launcher writes a per-run manifest. For a standalone manifest:

```bash
python3 scripts/write_run_manifest.py --output results/environment_manifest.json
```

To include SHA-256 hashes of the available scene/checkpoint files (potentially slow for the multi-gigabyte scene):

```bash
python3 scripts/write_run_manifest.py --output results/environment_manifest.json --hash-assets
```

Run `python3 scripts/check_reproduction_assets.py` for path checks and
`python3 scripts/verify_asset_checksums.py` after obtaining the referenced
assets. These checks do not certify GPU kernel compatibility or successful end-to-end inference.

## Still needed for a true supported lock

- Confirm an Isaac Sim production release (not RC) and a ROS 2 Humble bridge configuration that is actually tested together.
- Capture exact distro package versions, Python interpreter paths, pip/conda package versions, CUDA runtime/toolkit, driver, and model-source commits from the successful run.
- Export a clean environment/container definition and validate from a fresh machine with no repository build products or caches.
- Ensure any supplied model weights and scene dependencies are legally redistributable or provide approved download instructions.
