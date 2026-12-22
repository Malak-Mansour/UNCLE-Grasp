# UNCLE-Grasp

**Uncertainty-aware perception and grasping for strawberry harvesting.**

UNCLE-Grasp is a ROS 2 workspace for detecting strawberries, estimating 3D
geometry from RGB-D data, generating and evaluating grasp candidates, and
executing selected grasps with a Unitree Z1 arm.

![Motivation: occlusion, completion uncertainty, and risk-aware grasp decisions](static/images/fig1.png)

## Overview

The pipeline combines strawberry perception with uncertainty-aware shape
completion and grasp selection. It supports both Isaac Sim experiments and a
real-robot workflow.

The ROS workspace is organized around these packages:

- `strawberry_detector` - perception, point-cloud processing, and grasp
  proposal generation.
- `arm_control` - motion planning and arm/gripper execution.
- `z1_description` and `z1_moveit_config` - robot description and MoveIt
  configuration.
- `custom_srvs` and `se3_controller` - project-specific service and control
  interfaces.

## Requirements

- Ubuntu 22.04 with ROS 2 Humble
- MoveIt 2, `colcon`, and `rosdep`
- Isaac Sim 5 or 6 for simulation
- A compatible NVIDIA GPU and driver for GPU-based perception/simulation
- The external [Uncertainty-aware grasping
  repository](https://github.com/Malak-Mansour/Uncertainty_aware_grasping)
  and its model dependencies/checkpoints for completion-based detection
- Unitree Z1 and RealSense hardware for the real-robot workflow

The Isaac Sim scene assets are maintained separately from this repository; see
the [simulation guide](sim_exp_instr.md) for the expected paths.

## Reproducing the paper results

This repository is **not yet a complete, self-contained reproduction package**.
It contains ROS application code and launch scripts, but exact paper reproduction
also requires external simulation assets, trained model repositories/checkpoints,
and trial data that are not versioned here. The current detector defaults and
AC-GOM collector are useful for running the system and collecting grasp-execution
rows, but they do not by themselves implement or score the complete paper
benchmark. See [docs/REPRODUCING_RESULTS.md](docs/REPRODUCING_RESULTS.md) for the
known gaps and the steps needed to close them.

For verified runtime asset URLs, availability, sizes, licensing notes, and
checksums, see [docs/ASSET_SOURCES.md](docs/ASSET_SOURCES.md). SAM 2 has an
official direct download; the custom PointAttN checkpoint, exact PyTorch
Contact-GraspNet checkpoint, and full Isaac scene bundle do not currently have
verified public download links. Do not assume the upstream benchmark weights are
byte- or model-equivalent.

See [docs/REFERENCE_ENVIRONMENT.md](docs/REFERENCE_ENVIRONMENT.md) for the
observed workstation details and the unresolved Isaac Sim/ROS Python compatibility
warning. A colcon build alone does not establish that the simulator bridge works.

For a descriptive summary of an AC-GOM CSV produced by this checkout, run:

```bash
python3 scripts/summarize_ac_gom.py results/ac_gom_dataset/run.csv
```

This reports outcomes over recorded grasp rows only. It is **not** the paper's
success-over-attempted, attempt-rate, or overall-success evaluation; the current
collector does not record abstained/unattempted targets or all benchmark labels.

## Setup

Clone the repository and install ROS dependencies:

```bash
git clone https://github.com/Malak-Mansour/UNCLE-Grasp.git
cd UNCLE-Grasp

source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -y
```

The SAM 2 checkpoint is not included in the repository. Download it before
building:

```bash
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt \
  -o src/strawberry_detector/resource/sam2_hiera_small.pt
```

Build and source the workspace:

```bash
colcon build --symlink-install
source install/setup.bash
```

Before running detection, set `UNCERTAINTY_GRASPING_ROOT` to the root of the
external grasping checkout. The checkout must contain the PointAttN and
Contact-GraspNet components expected by the detector:

```bash
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping
```

For a checkout whose directory name does not match the import path used by
older model code, the runtime resolver registers the expected package name.
Install the external repository's Python/CUDA dependencies into the same Python
environment ROS 2 uses. Provide the model checkpoints separately; they are not
distributed with this repository. By default the detector selects the MC-dropout
PointAttN checkpoint at
`PointAttN_Modified_uncertainty/log/PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth`.
Override it with `UNCLE_COMPLETION_CKPT` when using a different checkpoint.
Contact-GraspNet weights default to
`contact_graspnet_pytorch/contact_graspnet_pytorch/checkpoints/contact_graspnet/checkpoints/model.pt`;
set `CONTACT_GRASPNET_CKPT_DIR` to the directory containing the nested
`checkpoints/model.pt` if your checkout stores them elsewhere.

Run the preflight after setting `UNCERTAINTY_GRASPING_ROOT`, `ISAACSIM_ROOT`,
and `UNCLE_CONTENT_ROOT` (the content directory defaults to `../content`):

```bash
python3 scripts/check_reproduction_assets.py
```

This verifies required paths only; it does not download assets or validate
software versions. See [docs/REPRODUCING_RESULTS.md](docs/REPRODUCING_RESULTS.md)
for the remaining requirements for exact result reproduction.

## Run a simulated grasp

Start each component in its own terminal from the repository root. Start the
Isaac scene first, and wait for it to finish loading before starting MoveIt.

**Terminal 1 — Isaac Sim**

```bash
export ISAACSIM_ROOT=/path/to/isaacsim_6.0.0
./run_sim.sh --headless
```

**Terminal 2 — MoveIt**

```bash
./run_move_group.sh
```

**Terminal 3 — arm control**

```bash
./run_control.sh
```

**Terminal 4 — strawberry detection**

```bash
source /opt/ros/humble/setup.bash
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping
./run_detection.sh
```

**Terminal 5 — request detection and start the grasp cycle**

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 service call /strawberry_detection custom_srvs/srv/Detection3dArray "{}"
```

The detector script in this repository is named `run_detection.sh` (singular).
The service call above requests a detection; the running control node processes
the resulting grasp poses. For the one-command dataset workflow and simulation
asset layout, see [sim_exp_instr.md](sim_exp_instr.md).

## Real robot

Hardware setup includes Z1 network/controller configuration, camera setup, and
a `/robot_ready` handshake. Follow [real_exp_instr.md](real_exp_instr.md)
before running the real-robot sequence.

## Outputs

Build products, ROS logs, model checkpoints, and experiment results are not
intended to be committed. Dataset collection writes to the directory passed
with `--output-dir` (default: `results/ac_gom_dataset`).
