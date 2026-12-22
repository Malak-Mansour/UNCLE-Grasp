# UNCLE-Grasp

**Uncertainty-aware perception and grasping for strawberry harvesting.**

UNCLE-Grasp is a ROS 2 workspace for detecting strawberries, estimating 3D
geometry from RGB-D data, generating and evaluating grasp candidates, and
executing selected grasps with a Unitree Z1 arm.

![UNCLE-Grasp motivation and risk-aware grasping pipeline](uncle-figure.png)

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

Install that repository's Python/CUDA dependencies and checkpoints according
to its setup instructions. Keep the ROS and model Python environments
compatible.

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
