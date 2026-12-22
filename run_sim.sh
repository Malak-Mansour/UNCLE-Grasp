#!/usr/bin/env bash

sanitize_path() {
  local path_part
  local cleaned=()
  local old_ifs="$IFS"
  IFS=':'
  for path_part in $PATH; do
    case "$path_part" in
      */anaconda3/bin|*/anaconda3/condabin)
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

ensure_omnihub() {
  local hub_bin="$HOME/.local/share/ov/pkg/hub-1.0.2/target/release/hub"
  local hub_config="/tmp/hub-${USER}-codex-prelaunch.config.json"

  if [[ ! -x "$hub_bin" ]]; then
    return 0
  fi

  pkill -9 -f "^${hub_bin} --mode=shared" >/dev/null 2>&1 || true
  rm -f "/tmp/hub-${USER}.lock" /tmp/hub-"${USER}"-*.config.json /tmp/hub.port "$hub_config"

  nohup "$hub_bin" --mode=shared --write-config "$hub_config" -- >/dev/null 2>&1 &

  for _ in {1..50}; do
    if [[ -s "$hub_config" ]]; then
      return 0
    fi
    sleep 0.1
  done

  echo "Warning: OmniHub did not finish prelaunch; Isaac Sim may stall during startup." >&2
}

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
export PATH="$(sanitize_path)"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export __NV_PRIME_RENDER_OFFLOAD=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONTENT_ROOT="${UNCLE_CONTENT_ROOT:-$PROJECT_ROOT/content}"
RUN_SIM_PY="$CONTENT_ROOT/script/run_sim.py"
USD_PATH="$CONTENT_ROOT/5_strawberries_0.0.usda"

if [[ ! -f "$RUN_SIM_PY" || ! -f "$USD_PATH" ]]; then
  echo "Isaac Sim scene files are missing." >&2
  echo "Expected $RUN_SIM_PY and $USD_PATH, or set UNCLE_CONTENT_ROOT." >&2
  exit 1
fi

isaacsim_root="${ISAACSIM_ROOT:-}"
if [[ -z "$isaacsim_root" ]]; then
  for candidate in "$HOME/isaacsim_6.0.0" "$HOME/isaacsim_5.0"; do
    if [[ -x "$candidate/python.sh" ]]; then
      isaacsim_root="$candidate"
      break
    fi
  done
fi

if [[ -z "$isaacsim_root" || ! -x "$isaacsim_root/python.sh" ]]; then
  echo "Isaac Sim launcher not found." >&2
  echo "Set ISAACSIM_ROOT to the Isaac Sim installation directory." >&2
  exit 1
fi

ensure_omnihub

"$isaacsim_root/python.sh" \
  "$RUN_SIM_PY" \
  --usd_path "$USD_PATH" \
  "$@"
