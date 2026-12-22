from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation as R

from .algo_dropout import filter_grasps_dropout, jaws_intersect_pc_ultra_fast
from .grasp_utils import is_grasp_vertical


FRONT_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)
FRONT_DOT_THRESH = 0.7
# Contact-GraspNet uses +Z for approach and +X for jaw width; the Z1 tool uses
# +X for approach and +Y for jaw width.
CONTACT_GRASPNET_FROM_Z1_TOOL = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)


@dataclass
class CandidateGrasp:
    original_index: int
    filtered_index: int
    grasp_cam: np.ndarray
    grasp_world: np.ndarray
    score: float
    force_closure_epsilon: float
    local_uncertainty: float
    global_uncertainty: float
    approach_angle_deg: float
    jaw_clearance: float
    vertical_alignment: float
    centroid_distance: float

    def execution_pose(self, target_center_world: Optional[np.ndarray] = None) -> Pose:
        pose = Pose()
        if target_center_world is None:
            pose.position.x = float(self.grasp_world[0, 3])
            pose.position.y = float(self.grasp_world[1, 3])
            pose.position.z = float(self.grasp_world[2, 3])
        else:
            pose.position.x = float(target_center_world[0])
            pose.position.y = float(target_center_world[1])
            pose.position.z = float(target_center_world[2])
        tool_rotation_world = self.grasp_world[:3, :3] @ CONTACT_GRASPNET_FROM_Z1_TOOL
        quat = R.from_matrix(tool_rotation_world).as_quat()
        pose.orientation.x = float(quat[0])
        pose.orientation.y = float(quat[1])
        pose.orientation.z = float(quat[2])
        pose.orientation.w = float(quat[3])
        return pose


def compute_sigma(std_out2: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], float]:
    if std_out2 is None:
        return None, float("nan")
    sigma = np.sqrt((std_out2 ** 2).mean(axis=1))
    if sigma.size == 0:
        return sigma, float("nan")
    return sigma, float(sigma.mean())


def transform_grasp_to_world(grasp_cam: np.ndarray, rot_cam_to_world: np.ndarray, trans_cam_to_world: np.ndarray) -> np.ndarray:
    t_cam_to_world = np.eye(4, dtype=np.float32)
    t_cam_to_world[:3, :3] = rot_cam_to_world
    t_cam_to_world[:3, 3] = trans_cam_to_world
    return t_cam_to_world @ grasp_cam


def filter_front_and_jaw_indices(
    pc_full: np.ndarray,
    raw_grasps: Sequence[np.ndarray],
    front_axis: np.ndarray,
    dot_thresh: float = 0.7,
    jaw_offset: float = 0.04,
    line_extension: float = 0.2,
    jaw_thresh: float = 0.005,
    filter_vertical: bool = True,
    vertical_thresh: float = 0.7,
) -> List[int]:
    keep: List[int] = []
    for idx, grasp in enumerate(raw_grasps):
        if filter_vertical and is_grasp_vertical(grasp, vertical_thresh):
            continue

        approach = grasp[:3, 2] / (np.linalg.norm(grasp[:3, 2]) + 1e-8)
        if np.dot(approach, front_axis) < dot_thresh:
            continue

        center = grasp[:3, 3]
        x_axis = grasp[:3, 0] / (np.linalg.norm(grasp[:3, 0]) + 1e-8)
        jaw_l = center - jaw_offset * x_axis
        jaw_r = center + jaw_offset * x_axis
        line_l = (jaw_l, jaw_l + line_extension * approach)
        line_r = (jaw_r, jaw_r + line_extension * approach)

        if not jaws_intersect_pc_ultra_fast(pc_full, line_l, line_r, thresh=jaw_thresh):
            keep.append(idx)

    return keep


def filter_candidate_indices(
    mode: str,
    pc_full: np.ndarray,
    raw_grasps: Sequence[np.ndarray],
    raw_scores: np.ndarray,
    sigma: Optional[np.ndarray],
    global_uncertainty: float,
) -> List[int]:
    mode = mode.lower()
    grasps_dict = {-1: np.array(raw_grasps)}
    scores_dict = {-1: np.array(raw_scores)}

    if mode == "dropout" and sigma is not None and np.isfinite(global_uncertainty):
        filtered_grasps, _, _ = filter_grasps_dropout(
            pc_full,
            grasps_dict,
            scores_dict,
            sigma=sigma,
            mean_sigma=global_uncertainty,
            front_axis=FRONT_AXIS,
            dot_thresh=FRONT_DOT_THRESH,
        )
        if filtered_grasps is None:
            return []
        filtered_set = filtered_grasps[-1]
        return [idx for idx, grasp in enumerate(raw_grasps) if any(np.allclose(grasp, kept) for kept in filtered_set)]

    if mode in {"no_dropout", "ville", "dropout"}:
        return filter_front_and_jaw_indices(
            pc_full,
            raw_grasps,
            front_axis=FRONT_AXIS,
            dot_thresh=FRONT_DOT_THRESH,
        )

    return list(range(len(raw_grasps)))


def build_candidate_grasp(
    filtered_index: int,
    original_index: int,
    raw_grasps: Sequence[np.ndarray],
    raw_scores: np.ndarray,
    pc_full: np.ndarray,
    sigma: Optional[np.ndarray],
    global_uncertainty: float,
    rot_cam_to_world: np.ndarray,
    trans_cam_to_world: np.ndarray,
    target_center_world: np.ndarray,
) -> CandidateGrasp:
    grasp_cam = np.array(raw_grasps[original_index], copy=True)
    grasp_world = transform_grasp_to_world(grasp_cam, rot_cam_to_world, trans_cam_to_world)
    grasp_center_world = grasp_world[:3, 3].copy()
    if target_center_world is not None:
        approach_axis = grasp_world[:3, 2]
        approach_axis_norm = approach_axis / (np.linalg.norm(approach_axis) + 1e-8)
        delta_to_center = target_center_world - grasp_center_world
        forward_component = float(np.dot(delta_to_center, approach_axis_norm))
        grasp_world = grasp_world.copy()
        grasp_world[:3, 3] += approach_axis_norm * forward_component
        grasp_center_world = grasp_world[:3, 3]

    approach = grasp_cam[:3, 2] / (np.linalg.norm(grasp_cam[:3, 2]) + 1e-8)
    approach_angle = float(np.degrees(np.arccos(np.clip(np.dot(approach, FRONT_AXIS), -1.0, 1.0))))
    vertical_alignment = float(abs(np.dot(
        grasp_world[:3, 0] / (np.linalg.norm(grasp_world[:3, 0]) + 1e-8),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )))

    return CandidateGrasp(
        original_index=original_index,
        filtered_index=filtered_index,
        grasp_cam=grasp_cam,
        grasp_world=grasp_world,
        score=float(raw_scores[original_index]),
        force_closure_epsilon=float("nan"),
        local_uncertainty=float("nan"),
        global_uncertainty=global_uncertainty,
        approach_angle_deg=approach_angle,
        jaw_clearance=float("nan"),
        vertical_alignment=vertical_alignment,
        centroid_distance=float(np.linalg.norm(grasp_center_world - target_center_world)),
    )


def _normalize_row_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


class IncrementalDatasetWriter:
    def __init__(self, output_dir: Path, basename: str):
        self.output_dir = output_dir
        self.basename = basename
        self.csv_path = output_dir / f"{basename}.csv"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._header_written = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self.row_count = 0
        if self._header_written:
            with self.csv_path.open("r", newline="") as handle:
                self.row_count = max(sum(1 for _ in handle) - 1, 0)

    def append_row(self, row: Dict) -> None:
        normalized_row = {key: _normalize_row_value(value) for key, value in row.items()}
        with self.csv_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(normalized_row.keys()))
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(normalized_row)
            handle.flush()
            os.fsync(handle.fileno())
        self.row_count += 1

    def finalize(self) -> Path:
        if self.row_count <= 0:
            raise ValueError("No dataset rows to save.")

        try:
            import pandas as pd  # type: ignore

            frame = pd.read_csv(self.csv_path)
            parquet_path = self.output_dir / f"{self.basename}.parquet"
            frame.to_parquet(parquet_path, index=False)
            return parquet_path
        except Exception:
            return self.csv_path


def write_dataset_rows(output_dir: Path, basename: str, rows: Iterable[Dict]) -> Path:
    writer = IncrementalDatasetWriter(output_dir, basename)
    for row in rows:
        writer.append_row(row)
    return writer.finalize()
