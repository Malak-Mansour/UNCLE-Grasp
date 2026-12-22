# Simulation Guide

This guide covers the Isaac Sim workflow for UNCLE-Grasp. For ROS installation
and workspace build instructions, see the [main README](README.md).
The commands below are setup and smoke-test instructions, not a complete
reproduction of the paper's quantitative benchmark. See
[docs/REPRODUCING_RESULTS.md](docs/REPRODUCING_RESULTS.md) for the current
reproducibility status and missing benchmark artifacts.

## Prerequisites

- Ubuntu 22.04 with ROS 2 Humble and MoveIt 2
- A supported Isaac Sim 5 or 6 installation and a compatible NVIDIA driver
- A built UNCLE-Grasp workspace
- The external
  [Uncertainty-aware grasping repository](https://github.com/Malak-Mansour/Uncertainty_aware_grasping),
  including its PointAttN and Contact-GraspNet components and model checkpoints
- The SAM 2 checkpoint described in the [main README](README.md#setup)

The simulation scene is not stored in this repository. `run_sim.sh` expects the
following sibling layout:

```text
workspace/
├── UNCLE-Grasp/
└── content/
    ├── 5_strawberries_0.0.usda
    └── script/run_sim.py
```

Set the paths for your installation and external grasping checkout:

```bash
export ISAACSIM_ROOT=/path/to/isaacsim_6.0.0
export UNCLE_CONTENT_ROOT=/path/to/content
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping
export UNCLE_GRASP_SELECTION_MODE=dropout
export UNCLE_MC_SAMPLES=20
```

`run_sim.sh` can auto-detect Isaac Sim under `~/isaacsim_6.0.0` or
`~/isaacsim_5.0`; set `ISAACSIM_ROOT` explicitly if it is installed elsewhere.
The detector and dataset runner use `UNCERTAINTY_GRASPING_ROOT` to locate the
external model code. `UNCLE_CONTENT_ROOT` must contain the scene file and
`script/run_sim.py`; it can be outside the repository and does not need to be a
sibling directory. The detector now defaults to MC-dropout selection. Set
`UNCLE_COMPLETION_CKPT` or `CONTACT_GRASPNET_CKPT_DIR` if your weights are stored
at non-default locations. Run `python3 scripts/check_reproduction_assets.py`
before launching to catch missing paths.

## Run a manual grasp

Run each component in a separate terminal from the `UNCLE-Grasp` directory.
Start Isaac Sim first and wait for the scene to finish loading.

**Terminal 1 — Isaac Sim**

```bash
./run_sim.sh --headless
```

Omit `--headless` to launch with the simulator UI.

**Terminal 2 — MoveIt**

```bash
./run_move_group.sh
```

**Terminal 3 — arm control**

```bash
./run_control.sh
```

**Terminal 4 — detector**

```bash
source /opt/ros/humble/setup.bash
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping
./run_detection.sh
```

**Terminal 5 — trigger detection and grasping**

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 service call /strawberry_detection custom_srvs/srv/Detection3dArray "{}"
```

The service call requests a detection; the running control node handles the
resulting grasp poses. The detector launcher is named `run_detection.sh`
(singular).

The simulation uses Isaac's live `/joint_states` and the `arm_control`
trajectory action servers. Do **not** start another mock `ros2_control_node`
or controller spawners alongside this launch: that creates competing joint
state sources and duplicate trajectory action servers.

## Collect an AC-GOM dataset

The dataset runner launches Isaac Sim, MoveIt, the AC-GOM executor, and the
collector. Do not start the manual workflow terminals at the same time.

```bash
source /opt/ros/humble/setup.bash
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping

./run_ac_gom_dataset.sh \
  --with-sim \
  --headless \
  --with-move-group \
  --enable-neighbor-monitor \
  --sim-startup-sec 300 \
  --scene-runs 1 \
  --max-strawberries 1 \
  --max-grasps-per-strawberry 5 \
  --output-dir results/ac_gom_dataset \
  --output-prefix run
```

The example uses a conservative five-minute delay after Isaac Sim starts,
which helps on slow or cold starts. Reduce `--sim-startup-sec` only after
confirming that the scene and ROS interfaces are ready sooner. Run
`./run_ac_gom_dataset.sh --help` for all options. CSV results are written under
the selected output directory. This collector logs outcomes for executed grasp
candidates; it does not record abstained or otherwise unattempted targets and
must not be used by itself to calculate the paper's attempt-rate or overall-
success metrics. For descriptive counts over its recorded rows, see
`scripts/summarize_ac_gom.py`.

## Troubleshooting

- If Isaac Sim cannot find the scene, verify both files under `../content/`.
- If scene files are stored elsewhere, set `UNCLE_CONTENT_ROOT` to the content
  directory containing `5_strawberries_0.0.usda` and `script/run_sim.py`.
- If Isaac Sim is installed outside the auto-detected locations, set
  `ISAACSIM_ROOT` to the directory containing its `python.sh`.
- If the detector cannot load grasp models, verify the external checkout
  layout and its Python/CUDA dependencies, then set
  `UNCERTAINTY_GRASPING_ROOT` in the detector terminal.
- Start MoveIt only after Isaac Sim has loaded and is publishing live robot
  state.
