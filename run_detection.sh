#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$SCRIPT_DIR"

is_enabled() {
  case "${1,,}" in
    0|false|no|off) return 1 ;;
    *) return 0 ;;
  esac
}

NEEDS_EXTERNAL=0
if is_enabled "${UNCLE_USE_COMPLETION:-true}" || is_enabled "${UNCLE_USE_GRASPNET:-true}"; then
  NEEDS_EXTERNAL=1
fi
POINTATTN_ROOT=""
CONTACT_ROOT=""
if [[ "$NEEDS_EXTERNAL" -eq 1 ]]; then
  if [[ -z "${UNCERTAINTY_GRASPING_ROOT:-}" || ! -d "$UNCERTAINTY_GRASPING_ROOT" ]]; then
    echo "Set UNCERTAINTY_GRASPING_ROOT to the external model-code checkout." >&2
    exit 1
  fi
  UNCERTAINTY_GRASPING_ROOT="$(cd "$UNCERTAINTY_GRASPING_ROOT" && pwd)"
  POINTATTN_ROOT="$UNCERTAINTY_GRASPING_ROOT/PointAttN_Modified_uncertainty"
  if [[ ! -d "$POINTATTN_ROOT" ]]; then
    POINTATTN_ROOT="$UNCERTAINTY_GRASPING_ROOT/PointAttN-Modified_uncertainty"
  fi
  CONTACT_ROOT="$UNCERTAINTY_GRASPING_ROOT/contact_graspnet_pytorch/contact_graspnet_pytorch"
  if is_enabled "${UNCLE_USE_COMPLETION:-true}" && [[ ! -f "$POINTATTN_ROOT/test_pcn_MC.py" ]]; then
    echo "PointAttN source is missing under $UNCERTAINTY_GRASPING_ROOT." >&2
    exit 1
  fi
  if is_enabled "${UNCLE_USE_GRASPNET:-true}" && [[ ! -f "$CONTACT_ROOT/inference.py" ]]; then
    echo "Contact-GraspNet inference.py is missing under $UNCERTAINTY_GRASPING_ROOT." >&2
    exit 1
  fi
  export UNCERTAINTY_GRASPING_ROOT
fi
if [[ ! -f "$WORKSPACE_ROOT/src/strawberry_detector/resource/sam2_hiera_small.pt" ]]; then
  echo "SAM 2 checkpoint is missing. Download it as described in README.md before building." >&2
  exit 1
fi

export PYTHONPATH="$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6+PTX}"

source "$WORKSPACE_ROOT/install/local_setup.sh"
cd "$WORKSPACE_ROOT"
ros2 run strawberry_detector strawberry_detector --ros-args -p use_sim_time:=true
