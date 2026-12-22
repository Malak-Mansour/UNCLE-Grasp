#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$SCRIPT_DIR"

export PYTHONPATH="$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${UNCERTAINTY_GRASPING_ROOT:-}" ]]; then
  export PYTHONPATH="$(dirname "$UNCERTAINTY_GRASPING_ROOT"):$UNCERTAINTY_GRASPING_ROOT/contact_graspnet_pytorch/contact_graspnet_pytorch:$UNCERTAINTY_GRASPING_ROOT/PointAttN_Modified_uncertainty:$PYTHONPATH"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6+PTX}"

source "$WORKSPACE_ROOT/install/local_setup.sh"
ros2 run strawberry_detector strawberry_detector --ros-args -p use_sim_time:=true
