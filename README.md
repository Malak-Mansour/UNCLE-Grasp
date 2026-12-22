# UNCLE-Grasp

ROS 2 workspace for strawberry perception and robotic grasping with a Unitree
Z1 arm. The workspace includes ROS packages, launch scripts, and supporting
simulation and real-robot notes.

## Requirements

- Ubuntu 22.04 and ROS 2 Humble
- `colcon` and `rosdep`
- MoveIt 2 for motion planning
- Isaac Sim for the simulation workflow
- Unitree Z1 and RealSense hardware for the real-robot workflow
- External grasp-completion dependencies used by the detector

The SAM 2 checkpoint is not stored in this repository because it exceeds
GitHub's regular file size limit. Download the upstream `sam2_hiera_small.pt`
checkpoint before building:

```bash
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt \
  -o src/strawberry_detector/resource/sam2_hiera_small.pt
```

## Build

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -y
colcon build --symlink-install
source install/setup.bash
```

If the external grasp-completion repository is installed separately, set
`UNCERTAINTY_GRASPING_ROOT` to its root directory before running detection.

## Run

After building and sourcing the workspace, run each required script in its own
terminal from the repository root:

```bash
./run_move_group.sh
```

```bash
./run_control.sh
```

```bash
./run_detection.sh
```

`run_ac_gom_dataset.sh --help` lists the simulation dataset collection options.
See [sim_exp_instr.md](sim_exp_instr.md) and
[real_exp_instr.md](real_exp_instr.md) for workflow-specific setup notes.

Build products, ROS logs, the large SAM 2 checkpoint, and experiment outputs are
intentionally excluded from version control. Recreate experiment outputs by
running the relevant simulation or robot workflow.
