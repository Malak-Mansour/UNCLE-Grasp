#!/usr/bin/env bash

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$SCRIPT_DIR"

WITH_MOVE_GROUP=0
WITH_SIM=0
HEADLESS_SIM=0
ENABLE_NEIGHBOR_MONITOR=0
AUTO_SHUTDOWN=true
OUTPUT_DIR="results/ac_gom_dataset"
OUTPUT_PREFIX="ac_gom_dataset"
RUN_DELAY_SEC="1.0"
ISAAC_ROOT_OVERRIDE=""
SCENE_RUNS=1
MAX_STRAWBERRIES=0
MAX_GRASPS_PER_STRAWBERRY=0
SIM_STARTUP_SEC=""

sanitize_path_var() {
  local input_value="$1"
  local path_part
  local cleaned=()
  local old_ifs="$IFS"
  IFS=':'
  for path_part in $input_value; do
    case "$path_part" in
      *anaconda3*)
        continue
        ;;
    esac
    cleaned+=("$path_part")
  done
  IFS="$old_ifs"

  local joined=""
  for path_part in "${cleaned[@]}"; do
    if [[ -n "$joined" ]]; then
      joined+=":"
    fi
    joined+="$path_part"
  done
  printf '%s\n' "$joined"
}

normalize_float_arg() {
  python3 - "$1" <<'PY'
import sys

raw = sys.argv[1]
try:
    value = float(raw)
except ValueError:
    raise SystemExit(f"Invalid floating-point value: {raw}")

formatted = f"{value:.6f}".rstrip("0").rstrip(".")
if "." not in formatted:
    formatted += ".0"
print(formatted)
PY
}

usage() {
  cat <<'EOF'
Usage: ./run_ac_gom_dataset.sh [options]

Options:
  --with-move-group      Launch MoveIt sim stack before AC-GOM collection
  --with-sim             Launch Isaac Sim before AC-GOM collection
  --headless             Run Isaac Sim headless (only valid with --with-sim)
  --enable-neighbor-monitor
                        Enable neighbor-strawberry contact monitoring in Isaac Sim
  --output-dir DIR       Dataset output directory
  --output-prefix NAME   Dataset filename prefix
  --run-delay-sec SEC    Delay before the generator starts checking inputs
  --scene-runs N         Number of scene collections to perform in one run
  --max-strawberries N   Maximum strawberries to attempt per scene (0 = all)
  --max-grasps-per-strawberry N
                        Maximum filtered grasps to execute per strawberry (0 = all)
  --isaac-root PATH      Isaac Sim root to use when launching --with-sim
  --sim-startup-sec SEC  Wait time after launching Isaac Sim before MoveIt stack startup
  --no-auto-shutdown     Keep the generator alive after collection
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-move-group)
      WITH_MOVE_GROUP=1
      shift
      ;;
    --with-sim)
      WITH_SIM=1
      shift
      ;;
    --headless)
      HEADLESS_SIM=1
      shift
      ;;
    --enable-neighbor-monitor)
      ENABLE_NEIGHBOR_MONITOR=1
      shift
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-prefix)
      OUTPUT_PREFIX="$2"
      shift 2
      ;;
    --run-delay-sec)
      RUN_DELAY_SEC="$2"
      shift 2
      ;;
    --scene-runs)
      SCENE_RUNS="$2"
      shift 2
      ;;
    --max-strawberries)
      MAX_STRAWBERRIES="$2"
      shift 2
      ;;
    --max-grasps-per-strawberry)
      MAX_GRASPS_PER_STRAWBERRY="$2"
      shift 2
      ;;
    --isaac-root)
      ISAAC_ROOT_OVERRIDE="$2"
      shift 2
      ;;
    --sim-startup-sec)
      SIM_STARTUP_SEC="$2"
      shift 2
      ;;
    --no-auto-shutdown)
      AUTO_SHUTDOWN=false
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ "$HEADLESS_SIM" -eq 1 && "$WITH_SIM" -ne 1 ]]; then
  echo "--headless requires --with-sim" >&2
  exit 1
fi

RUN_DELAY_SEC="$(normalize_float_arg "$RUN_DELAY_SEC")"
if [[ -n "$SIM_STARTUP_SEC" ]]; then
  SIM_STARTUP_SEC="$(normalize_float_arg "$SIM_STARTUP_SEC")"
elif [[ "$HEADLESS_SIM" -eq 1 ]]; then
  SIM_STARTUP_SEC="8.0"
else
  SIM_STARTUP_SEC="30.0"
fi

unset PYTHONHOME
unset PYTHONPATH
unset CUDA_VISIBLE_DEVICES
unset CONDA_DEFAULT_ENV
unset CONDA_EXE
unset CONDA_PREFIX
unset CONDA_PREFIX_1
unset CONDA_PREFIX_2
unset CONDA_PROMPT_MODIFIER
unset CONDA_PYTHON_EXE
unset CONDA_SHLVL
unset _CE_CONDA
unset _CE_M
export PATH="$(sanitize_path_var "${PATH:-}")"
export LD_LIBRARY_PATH="$(sanitize_path_var "${LD_LIBRARY_PATH:-}")"

source /opt/ros/humble/setup.bash
source "$WORKSPACE_ROOT/install/local_setup.bash"
cd "$WORKSPACE_ROOT"

export PYTHONPATH="$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${UNCERTAINTY_GRASPING_ROOT:-}" ]]; then
  export PYTHONPATH="$(dirname "$UNCERTAINTY_GRASPING_ROOT"):$UNCERTAINTY_GRASPING_ROOT/contact_graspnet_pytorch/contact_graspnet_pytorch:$UNCERTAINTY_GRASPING_ROOT/PointAttN_Modified_uncertainty:$PYTHONPATH"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6+PTX}"

if [[ -n "$ISAAC_ROOT_OVERRIDE" ]]; then
  export ISAACSIM_ROOT="$ISAAC_ROOT_OVERRIDE"
elif [[ -z "${ISAACSIM_ROOT:-}" ]]; then
  for candidate in "$HOME/isaacsim_6.0.0" "$HOME/isaacsim_5.0"; do
    if [[ -x "$candidate/python.sh" ]]; then
      export ISAACSIM_ROOT="$candidate"
      break
    fi
  done
fi

ROS_LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"

pids=()

ros2_call() {
  env LD_PRELOAD="$ROS_LD_PRELOAD" ros2 "$@"
}

wait_for_controller_manager() {
  local max_attempts="${1:-30}"
  local attempt
  for ((attempt=1; attempt<=max_attempts; attempt++)); do
    if ros2 service type /controller_manager/list_controllers >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

ensure_sim_controllers_ready() {
  if ! wait_for_controller_manager 45; then
    echo "controller_manager services did not become available in time" >&2
    return 1
  fi

  ros2_call service call /controller_manager/configure_controller \
    controller_manager_msgs/srv/ConfigureController "{name: manipulator_gripper_controller}" >/dev/null 2>&1 || true
  ros2_call service call /controller_manager/configure_controller \
    controller_manager_msgs/srv/ConfigureController "{name: manipulator_controller}" >/dev/null 2>&1 || true
  ros2_call service call /controller_manager/configure_controller \
    controller_manager_msgs/srv/ConfigureController "{name: gripper_controller}" >/dev/null 2>&1 || true

  ros2_call service call /controller_manager/switch_controller \
    controller_manager_msgs/srv/SwitchController \
    "{activate_controllers: [manipulator_gripper_controller], deactivate_controllers: [manipulator_controller, gripper_controller], strictness: 1, activate_asap: true, timeout: {sec: 10, nanosec: 0}}" >/dev/null 2>&1 || true
}

cleanup() {
  local pid
  for pid in "${pids[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
      wait "$pid" >/dev/null 2>&1 || true
    fi
  done
}

trap cleanup EXIT INT TERM

if [[ "$WITH_SIM" -eq 1 ]]; then
  sim_args=()
  if [[ "$HEADLESS_SIM" -eq 1 ]]; then
    sim_args+=(--headless)
  fi
  if [[ "$ENABLE_NEIGHBOR_MONITOR" -eq 1 ]]; then
    sim_args+=(--enable-neighbor-monitor)
  fi
  stdbuf -o L "$WORKSPACE_ROOT/run_sim.sh" "${sim_args[@]}" &
  pids+=("$!")
  sleep "$SIM_STARTUP_SEC"
fi

if [[ "$WITH_MOVE_GROUP" -eq 1 ]]; then
  env LD_PRELOAD="$ROS_LD_PRELOAD" stdbuf -o L ros2 launch arm_control move_group_sim.launch.py use_rviz:=false &
  pids+=("$!")
  sleep 8
  ensure_sim_controllers_ready || true
fi

env LD_PRELOAD="$ROS_LD_PRELOAD" stdbuf -o L ros2 run arm_control ac_gom_executor_node --ros-args -p use_sim_time:=true &
pids+=("$!")
sleep 3

env LD_PRELOAD="$ROS_LD_PRELOAD" ros2 run strawberry_detector ac_gom_dataset_generator --ros-args \
  -p use_sim_time:=true \
  -p output_dir:="$OUTPUT_DIR" \
  -p output_prefix:="$OUTPUT_PREFIX" \
  -p run_delay_sec:="$RUN_DELAY_SEC" \
  -p scene_runs:="$SCENE_RUNS" \
  -p max_strawberries:="$MAX_STRAWBERRIES" \
  -p max_grasps_per_strawberry:="$MAX_GRASPS_PER_STRAWBERRY" \
  -p auto_shutdown:="$AUTO_SHUTDOWN"
