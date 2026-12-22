"""Resolve external PointAttN and Contact-GraspNet code and weights portably."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path


def _register_package(package_name: str, package_path: Path) -> None:
    """Register a source directory under the import name used by this project."""
    if package_name in sys.modules:
        return

    module = types.ModuleType(package_name)
    module.__package__ = package_name
    module.__path__ = [str(package_path)]
    init_file = package_path / "__init__.py"
    if init_file.is_file():
        module.__file__ = str(init_file)
        spec = importlib.util.spec_from_file_location(
            package_name,
            init_file,
            submodule_search_locations=[str(package_path)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load package initializer: {init_file}")
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = loaded
        spec.loader.exec_module(loaded)
        return

    sys.modules[package_name] = module


def _external_root() -> Path:
    raw_root = os.environ.get("UNCERTAINTY_GRASPING_ROOT", "").strip()
    if not raw_root:
        raise RuntimeError(
            "Set UNCERTAINTY_GRASPING_ROOT to the external "
            "Uncertainty_aware_grasping checkout before starting detection."
        )
    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError(f"UNCERTAINTY_GRASPING_ROOT is not a directory: {root}")
    return root


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.is_dir():
            return path
    expected = " or ".join(str(path) for path in paths)
    raise RuntimeError(f"Could not find the required model source directory: {expected}")


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean (true/false), got {value!r}")


USE_COMPLETION = env_bool("UNCLE_USE_COMPLETION", True)
USE_GRASPNET = env_bool("UNCLE_USE_GRASPNET", True)
EXTERNAL_ROOT = _external_root() if USE_COMPLETION or USE_GRASPNET else Path.cwd()
GRASP_SELECTION_MODE = os.environ.get("UNCLE_GRASP_SELECTION_MODE", "dropout").strip().lower()
if GRASP_SELECTION_MODE not in {"baseline", "no_dropout", "dropout", "ville"}:
    raise RuntimeError(f"Unsupported UNCLE_GRASP_SELECTION_MODE: {GRASP_SELECTION_MODE}")
POINTATTN_ROOT: Path | None = None
POINTATTN_CONFIG = ""
if USE_COMPLETION:
    POINTATTN_ROOT = Path(
        os.environ.get("UNCLE_POINTATTN_ROOT", "")
    ).expanduser().resolve() if os.environ.get("UNCLE_POINTATTN_ROOT") else _first_existing(
        EXTERNAL_ROOT / "PointAttN_Modified_uncertainty",
        EXTERNAL_ROOT / "PointAttN-Modified_uncertainty",
    )
    if not (POINTATTN_ROOT / "test_pcn_MC.py").is_file():
        raise RuntimeError(f"PointAttN source is missing test_pcn_MC.py under {POINTATTN_ROOT}")
    if not (POINTATTN_ROOT / "cfgs" / "PointAttN.yaml").is_file():
        raise RuntimeError(f"PointAttN config is missing under {POINTATTN_ROOT / 'cfgs'}")

    # Older checkouts use a fixed import name and disagree on dash/underscore
    # spelling for the PointAttN directory.
    _register_package("Uncertainty_aware_grasping_ros", EXTERNAL_ROOT)
    _register_package("Uncertainty_aware_grasping_ros.PointAttN_Modified_uncertainty", POINTATTN_ROOT)
    pointattn_path = str(POINTATTN_ROOT)
    if pointattn_path in sys.path:
        sys.path.remove(pointattn_path)
    sys.path.insert(0, pointattn_path)
    POINTATTN_CONFIG = str(POINTATTN_ROOT / "cfgs" / "PointAttN.yaml")

    uses_mc_completion = GRASP_SELECTION_MODE in {"dropout", "ville"}
    default_completion_ckpt = POINTATTN_ROOT / "log" / (
        "PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth"
        if uses_mc_completion else
        "PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn/best_cd_t_coarse_network.pth"
    )
    COMPLETION_CKPT = Path(
        os.environ.get("UNCLE_COMPLETION_CKPT", str(default_completion_ckpt))
    ).expanduser().resolve()
    if not COMPLETION_CKPT.is_file():
        raise RuntimeError(
            f"PointAttN checkpoint is missing: {COMPLETION_CKPT}. Set UNCLE_COMPLETION_CKPT "
            "to the checkpoint to use."
        )
else:
    COMPLETION_CKPT = Path(os.environ.get("UNCLE_COMPLETION_CKPT", ""))

CONTACT_GRASPNET_ROOT = Path(
    os.environ.get("UNCLE_CONTACT_GRASPNET_ROOT", "")
).expanduser().resolve() if os.environ.get("UNCLE_CONTACT_GRASPNET_ROOT") else (
    EXTERNAL_ROOT / "contact_graspnet_pytorch" / "contact_graspnet_pytorch"
)
CKPT_DIR = Path(os.environ.get(
    "CONTACT_GRASPNET_CKPT_DIR",
    str(CONTACT_GRASPNET_ROOT / "checkpoints" / "contact_graspnet"),
)).expanduser().resolve()

if USE_GRASPNET:
    if not (CONTACT_GRASPNET_ROOT / "inference.py").is_file():
        raise RuntimeError(f"Contact-GraspNet inference.py is missing under {CONTACT_GRASPNET_ROOT}")
    if not (CONTACT_GRASPNET_ROOT / "config_utils.py").is_file():
        raise RuntimeError(f"Contact-GraspNet config_utils.py is missing under {CONTACT_GRASPNET_ROOT}")
    if not (CKPT_DIR / "checkpoints" / "model.pt").is_file():
        raise RuntimeError(
            "Contact-GraspNet checkpoint is missing: "
            f"{CKPT_DIR / 'checkpoints' / 'model.pt'}. Set CONTACT_GRASPNET_CKPT_DIR "
            "to the checkpoint directory containing checkpoints/model.pt."
        )

    contact_path = str(CONTACT_GRASPNET_ROOT)
    sys.path.insert(0, contact_path)
    try:
        import config_utils  # type: ignore[import-not-found]
        from inference import inference as _contact_grasp_inference  # type: ignore[import-not-found]
        # Contact-GraspNet's `data` module is also a top-level name; remove it
        # from sys.modules after its imports have resolved so it cannot collide
        # with PointAttN's `dataset`/`utils` imports later.
        contact_data_module = sys.modules.get("data")
    except ImportError as exc:
        raise RuntimeError(
            "Could not import Contact-GraspNet. Install its Python dependencies in "
            "the same Python environment used by ROS 2."
        ) from exc
    finally:
        if contact_path in sys.path:
            sys.path.remove(contact_path)
    if contact_data_module is not None:
        sys.modules.pop("data", None)

    try:
        GLOBAL_CONFIG = config_utils.load_config(str(CKPT_DIR), batch_size=1, arg_configs=[])
    except Exception as exc:
        raise RuntimeError(f"Failed to load Contact-GraspNet config from {CKPT_DIR}: {exc}") from exc
else:
    GLOBAL_CONFIG = None

    _contact_grasp_inference = None


def cgnet_inference(*args, **kwargs):
    """Run Contact-GraspNet with its own bare `models` namespace isolated.

    Both external repositories use top-level `models`/`utils` imports. Keep
    PointAttN's modules cached for its already-loaded network, temporarily swap
    its top-level model package out while Contact-GraspNet initializes, then
    restore it after the call.
    """
    if not USE_GRASPNET or _contact_grasp_inference is None:
        raise RuntimeError("Contact-GraspNet inference requested while UNCLE_USE_GRASPNET=false")

    pointattn_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "models" or name.startswith("models.")
    }
    for name in pointattn_modules:
        sys.modules.pop(name, None)

    contact_path = str(CONTACT_GRASPNET_ROOT)
    contact_pointnet_path = str(CONTACT_GRASPNET_ROOT.parent / "Pointnet_Pointnet2_pytorch")
    injected_paths = [contact_pointnet_path, contact_path]
    for path in injected_paths:
        if path in sys.path:
            sys.path.remove(path)
    sys.path[:0] = injected_paths
    try:
        return _contact_grasp_inference(*args, **kwargs)
    finally:
        for name, module in list(sys.modules.items()):
            if (name == "models" or name.startswith("models.")) and name not in pointattn_modules:
                sys.modules.pop(name, None)
        sys.modules.update(pointattn_modules)
        for path in injected_paths:
            if path in sys.path:
                sys.path.remove(path)

DEFAULT_MODEL_NAME = (
    "PointAttN_baseline_cd_matching_f1_MC"
    if GRASP_SELECTION_MODE in {"dropout", "ville"}
    else "PointAttN_baseline_cd_matching_f1"
)
MODEL_NAME = os.environ.get("UNCLE_COMPLETION_MODEL", DEFAULT_MODEL_NAME)


DROPOUT_USE_OPTIMIZATION = env_bool("UNCLE_DROPOUT_USE_OPTIMIZATION", True)
LEAF_COVERAGE = float(os.environ.get("UNCLE_LEAF_COVERAGE", "0.3"))
LEAF_THICKNESS = float(os.environ.get("UNCLE_LEAF_THICKNESS", "0.5"))
MC_SAMPLES = int(os.environ.get("UNCLE_MC_SAMPLES", "20"))
if MC_SAMPLES < 2:
    raise RuntimeError("UNCLE_MC_SAMPLES must be at least 2 for an uncertainty estimate")
RANDOM_SEED = int(os.environ.get("UNCLE_RANDOM_SEED", "0"))
DOMAIN = os.environ.get("UNCLE_DOMAIN", "simulation").strip().lower()
if DOMAIN not in {"simulation", "physical"}:
    raise RuntimeError("UNCLE_DOMAIN must be 'simulation' or 'physical'")
default_uncertainty_threshold = "0.01" if DOMAIN == "simulation" else "0.0037"
GLOBAL_UNCERTAINTY_THRESHOLD = float(
    os.environ.get("UNCLE_GLOBAL_UNCERTAINTY_THRESHOLD", default_uncertainty_threshold)
)
LOCAL_UNCERTAINTY_THRESHOLD = float(
    os.environ.get("UNCLE_LOCAL_UNCERTAINTY_THRESHOLD", default_uncertainty_threshold)
)
if GLOBAL_UNCERTAINTY_THRESHOLD <= 0 or LOCAL_UNCERTAINTY_THRESHOLD <= 0:
    raise RuntimeError("UNCLE uncertainty thresholds must be positive")
