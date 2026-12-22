#!/usr/bin/env bash
set -euo pipefail

KERNEL="$(uname -r)"
TARGET_DRIVER_VERSION="580.95.05-0ubuntu1"

echo "Active kernel: ${KERNEL}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run this script with sudo:"
  echo "  sudo bash scripts/fix_nvidia_realtime_kernel.sh"
  exit 1
fi

if [[ "${KERNEL}" == *realtime* ]]; then
  echo "The realtime kernel is still not a supported target for this Isaac/NVIDIA repair."
  echo "Boot into a lowlatency kernel first, then rerun this script."
  exit 2
fi

PACKAGES=(
  "linux-headers-${KERNEL}"
  "nvidia-driver-580-open=${TARGET_DRIVER_VERSION}"
  "nvidia-dkms-580-open=${TARGET_DRIVER_VERSION}"
  "nvidia-kernel-common-580=${TARGET_DRIVER_VERSION}"
  "nvidia-kernel-source-580-open=${TARGET_DRIVER_VERSION}"
  "libnvidia-gl-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-compute-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-extra-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-decode-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-encode-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-fbc1-580=${TARGET_DRIVER_VERSION}"
  "xserver-xorg-video-nvidia-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-cfg1-580=${TARGET_DRIVER_VERSION}"
  "libnvidia-gpucomp-580=${TARGET_DRIVER_VERSION}"
  "nvidia-persistenced=${TARGET_DRIVER_VERSION}"
  "nvidia-firmware-580=${TARGET_DRIVER_VERSION}"
)

echo "Installing NVIDIA ${TARGET_DRIVER_VERSION} DKMS stack for the active kernel..."
if ! apt-get update; then
  echo "apt-get update failed."
  echo "Continuing with cached package metadata so unrelated third-party repo issues do not block the NVIDIA repair."
fi
apt-get install -y --no-install-recommends --allow-downgrades "${PACKAGES[@]}"

echo "Building DKMS modules for ${KERNEL}..."
dkms autoinstall -k "${KERNEL}"

echo "Refreshing initramfs..."
update-initramfs -u -k "${KERNEL}"

echo "Refreshing module dependencies..."
depmod -a "${KERNEL}"

echo "Loading NVIDIA kernel modules..."
modprobe nvidia
modprobe nvidia_uvm || true
modprobe nvidia_modeset || true
modprobe nvidia_drm || true

echo
echo "Verification:"
modinfo -F version nvidia || true
dkms status | grep '^nvidia/' || true
lsmod | grep '^nvidia' || true
ls -l /dev/nvidia* || true
nvidia-smi || true

echo
echo "Reboot once after this finishes, then rerun:"
echo "  bash run_sim.sh --headless --test"
