#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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

unset PYTHONHOME
unset PYTHONPATH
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
source "$SCRIPT_DIR/install/local_setup.bash"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"

stdbuf -o L ros2 launch arm_control move_group_sim.launch.py
