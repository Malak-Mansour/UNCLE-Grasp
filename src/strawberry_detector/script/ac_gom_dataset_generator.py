from __future__ import annotations

import glob
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import rclpy
import torch
from custom_srvs.srv import ExecuteAcGomTrial
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Empty

from .model_runtime import (
    CKPT_DIR,
    GLOBAL_CONFIG,
    cgnet_inference,
)

from .ac_gom_dataset_utils import (
    build_candidate_grasp,
    compute_sigma,
    IncrementalDatasetWriter,
    filter_candidate_indices,
)
from .algo_dropout import lcb_for_one_fruit
from .main import (
    COMPLETED_TOPIC,
    GRASP_SELECTION_MODE,
    PARTIAL_TOPIC,
    USE_COMPLETION,
    USE_GRASPNET,
    WORLD_FRAME,
    RGBDSubscriber,
    completion_forward,
    create_leaf_occlusion,
    dropout_confidence_from_occlusion,
    leaf_coverage,
    leaf_thickness,
)


class AcGomDatasetGenerator(RGBDSubscriber):
    def __init__(self):
        super().__init__(node_name="ac_gom_dataset_generator", enable_detection_service=False)

        self.declare_parameter("execution_service_name", "execute_ac_gom_trial")
        self.declare_parameter("output_dir", "results/ac_gom_dataset")
        self.declare_parameter("output_prefix", "ac_gom_dataset")
        self.declare_parameter("run_delay_sec", 1.0)
        self.declare_parameter("auto_shutdown", True)
        self.declare_parameter("dropout_mc_samples", 20)
        self.declare_parameter("scene_runs", 1)
        self.declare_parameter("max_strawberries", 0)
        self.declare_parameter("max_grasps_per_strawberry", 0)
        self.declare_parameter("execution_controller_id", 2)
        self.declare_parameter("scene_reset_topic", "reset")
        self.declare_parameter("scene_reset_wait_sec", 8.0)

        self.execution_service_name = self.get_parameter("execution_service_name").value
        self.output_dir = Path(self.get_parameter("output_dir").value)
        self.output_prefix = self.get_parameter("output_prefix").value
        self.auto_shutdown = bool(self.get_parameter("auto_shutdown").value)
        self.dropout_mc_samples = int(self.get_parameter("dropout_mc_samples").value)
        self.scene_runs = max(1, int(self.get_parameter("scene_runs").value))
        self.max_strawberries = max(0, int(self.get_parameter("max_strawberries").value))
        self.max_grasps_per_strawberry = max(0, int(self.get_parameter("max_grasps_per_strawberry").value))
        self.execution_controller_id = int(self.get_parameter("execution_controller_id").value)
        self.scene_reset_topic = self.get_parameter("scene_reset_topic").value
        self.scene_reset_wait_sec = max(0.0, float(self.get_parameter("scene_reset_wait_sec").value))

        self.execution_client = self.create_client(ExecuteAcGomTrial, self.execution_service_name)
        self.scene_reset_pub = self.create_publisher(Empty, self.scene_reset_topic, 10)
        self.collection_started = False
        self.collection_timer = self.create_timer(
            float(self.get_parameter("run_delay_sec").value),
            self._maybe_run_collection,
        )

    def _maybe_run_collection(self) -> None:
        if self.collection_started:
            return
        if self.rgb is None or self.cloud_xyz is None or self.transform is None:
            self.get_logger().info("Waiting for synchronized RGB-D data before starting dataset collection.")
            return
        if not self.execution_client.wait_for_service(timeout_sec=0.0):
            self.get_logger().info("Waiting for AC-GOM execution service.")
            return

        self.collection_started = True
        self.collection_timer.cancel()
        threading.Thread(target=self._run_collection_worker, daemon=True).start()

    def _run_collection_worker(self) -> None:
        try:
            saved_path = self.collect_dataset()
            self.get_logger().info(f"AC-GOM dataset rows saved to {saved_path}")
        except Exception as exc:
            self.get_logger().error(f"AC-GOM dataset collection failed: {exc}")
        finally:
            if self.auto_shutdown and rclpy.ok():
                self.destroy_node()
                rclpy.shutdown()

    def _wait_for_new_scene_data(self, previous_cloud_ns: int) -> None:
        deadline = time.monotonic() + self.scene_reset_wait_sec
        while rclpy.ok() and time.monotonic() < deadline:
            current_cloud = self.last_cloud_time
            if current_cloud is not None and current_cloud.nanoseconds > previous_cloud_ns:
                return
            time.sleep(0.1)
        raise TimeoutError(
            f"Timed out waiting {self.scene_reset_wait_sec:.1f}s for new point cloud after scene reset."
        )

    def _request_scene_reset(self, scene_run_index: int) -> None:
        previous_cloud_ns = self.last_cloud_time.nanoseconds if self.last_cloud_time is not None else -1
        self.get_logger().info(
            f"Requesting scene reset before scene run {scene_run_index}/{self.scene_runs}."
        )
        self.scene_reset_pub.publish(Empty())
        self._wait_for_new_scene_data(previous_cloud_ns)
        self.get_logger().info(f"Scene reset completed for scene run {scene_run_index}/{self.scene_runs}.")

    def get_strawberry_locations_with_ids(self, rgb_image):
        yolo_start = time.perf_counter()
        results = self.yolo_model.track(source=rgb_image, persist=True, conf=0.6, verbose=False)
        yolo_time = time.perf_counter() - yolo_start
        if results[0].boxes.id is None:
            self.get_logger().info(f"[Timing] YOLO inference: {yolo_time:.3f}s (no detections)")
            return None, None, None, None, None

        masks_list = []
        bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int).tolist()
        sam_time = 0.0
        with torch.inference_mode(), self._autocast_context():
            sam_start = time.perf_counter()
            self.predictor.set_image(rgb_image)
            sam_time += time.perf_counter() - sam_start
            for box in bboxes:
                input_box = np.array(box).reshape(1, 4)
                box_start = time.perf_counter()
                masks, _, _ = self.predictor.predict(box=input_box, multimask_output=False)
                sam_time += time.perf_counter() - box_start
                mask = (masks > 0).astype(np.uint8) * 255
                masks_list.append(mask[0])
        self.get_logger().info(
            f"[Timing] YOLO inference: {yolo_time:.3f}s, SAM inference: {sam_time:.3f}s ({len(bboxes)} boxes)"
        )

        centers, sizes, segmented_world, segmented_cam, strawberry_ids = [], [], [], [], []
        z_size = 0.03
        height, width, _ = self.cloud_xyz.shape

        for idx, mask in enumerate(masks_list):
            if mask is None:
                continue
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)

            z = self.cloud_xyz[:, :, 2]
            valid = (mask > 0) & np.isfinite(z) & (z < 2.0)
            uvs = np.argwhere(valid)
            if uvs.size == 0:
                continue
            rows, cols = uvs[:, 0], uvs[:, 1]
            pts_world = self.cloud_xyz[rows, cols, :]
            if pts_world.shape[0] < 10:
                continue
            pts_cam = self.cloud_cam_xyz[rows, cols, :] if self.cloud_cam_xyz is not None else None

            x_size = float(np.max(pts_world[:, 0]) - np.min(pts_world[:, 0]))
            y_size = float(np.max(pts_world[:, 1]) - np.min(pts_world[:, 1]))
            sizes.append(np.array([x_size, y_size, z_size], dtype=np.float32))
            centers.append(np.median(pts_world, axis=0).astype(np.float32))
            segmented_world.append(pts_world.copy())
            segmented_cam.append(pts_cam.copy() if pts_cam is not None else None)
            strawberry_ids.append(track_ids[idx])

        if not centers:
            return None, None, None, None, None
        return centers, sizes, segmented_world, segmented_cam, strawberry_ids

    def collect_dataset(self) -> Path:
        collection_id = time.strftime("%Y%m%d_%H%M%S")
        basename = f"{self.output_prefix}_{collection_id}"
        writer = IncrementalDatasetWriter(self.output_dir, basename)

        try:
            for scene_run_index in range(1, self.scene_runs + 1):
                if scene_run_index > 1:
                    self._request_scene_reset(scene_run_index)
                try:
                    self._collect_scene_run(writer, collection_id, scene_run_index)
                except Exception as exc:
                    self.get_logger().error(
                        "Scene run %d/%d failed in collection %s: %s" % (
                            scene_run_index,
                            self.scene_runs,
                            collection_id,
                            exc,
                        )
                    )
        except Exception as exc:
            if writer.row_count > 0:
                saved_path = writer.finalize()
                self.get_logger().warning(
                    "AC-GOM collection aborted after saving %d rows to %s: %s" % (
                        writer.row_count,
                        saved_path,
                        exc,
                    )
                )
                return saved_path
            raise

        if writer.row_count <= 0:
            raise RuntimeError("No AC-GOM dataset rows were generated.")

        return writer.finalize()

    def _collect_scene_run(
        self,
        writer: IncrementalDatasetWriter,
        collection_id: str,
        scene_run_index: int,
    ) -> None:
        if not USE_GRASPNET:
            raise RuntimeError("AC-GOM dataset generation requires GraspNet candidates. USE_GRASPNET is disabled.")

        rgb_image = self.rgb
        centers, _, segmented_world, segmented_cam, strawberry_ids = self.get_strawberry_locations_with_ids(rgb_image)
        if centers is None or segmented_world is None:
            raise RuntimeError(
                f"No strawberries detected for AC-GOM dataset generation in scene run {scene_run_index}."
            )

        transform = self.transform
        rot_cam_to_world = R.from_quat(
            [
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ]
        ).as_matrix().astype(np.float32)
        trans_cam_to_world = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float32,
        )

        centers_arr = np.array(centers)
        ordered_indices = list(np.argsort(np.linalg.norm(centers_arr, axis=1)))
        if self.max_strawberries > 0:
            ordered_indices = ordered_indices[: self.max_strawberries]
        if not ordered_indices:
            raise RuntimeError(
                f"No strawberries available after applying max_strawberries in scene run {scene_run_index}."
            )

        self.get_logger().info(
            "Starting scene run %d/%d with %d strawberry targets." % (
                scene_run_index,
                self.scene_runs,
                len(ordered_indices),
            )
        )

        for rank, idx in enumerate(ordered_indices, start=1):
            strawberry_id = str(strawberry_ids[idx]) if strawberry_ids is not None else f"rank_{rank}"
            try:
                target_center = np.asarray(centers_arr[idx], dtype=np.float32)
                self.get_logger().info(
                    "Scene run %d strawberry %s (%d/%d): preparing segmented cloud." % (
                        scene_run_index,
                        strawberry_id,
                        rank,
                        len(ordered_indices),
                    )
                )

                partial_world = self._clean_cloud(np.asarray(segmented_world[idx], dtype=np.float32))
                if partial_world.size == 0:
                    continue
                pts_cam = segmented_cam[idx]
                if pts_cam is None:
                    pts_cam = (partial_world - trans_cam_to_world) @ rot_cam_to_world
                partial_cam = self._clean_cloud(np.asarray(pts_cam, dtype=np.float32))
                partial_cam = create_leaf_occlusion(
                    partial_cam,
                    leaf_coverage=leaf_coverage,
                    leaf_thickness=leaf_thickness,
                )
                if partial_cam.size == 0:
                    continue
                partial_world = (partial_cam @ rot_cam_to_world.T) + trans_cam_to_world

                self._publish_cloud(partial_world, PARTIAL_TOPIC, frame_id=WORLD_FRAME, publisher=self.partial_pub)
                self._publish_cloud(
                    partial_cam,
                    "/partial_cloud_cam",
                    frame_id="shoulder_eye_camera",
                    publisher=self.partial_cam_pub,
                )

                max_points = 8192
                if partial_cam.shape[0] > max_points:
                    sample_idx = np.random.choice(partial_cam.shape[0], max_points, replace=False)
                    partial_cam_ds = partial_cam[sample_idx]
                else:
                    partial_cam_ds = partial_cam.copy()
                self.get_logger().info(
                    "Scene run %d strawberry %s: partial cloud has %d points (%d after downsample)." % (
                        scene_run_index,
                        strawberry_id,
                        partial_cam.shape[0],
                        partial_cam_ds.shape[0],
                    )
                )

                self._empty_cuda_cache()
                if USE_COMPLETION and self.completion_model is not None:
                    self.get_logger().info(
                        "Scene run %d strawberry %s: running point cloud completion." % (
                            scene_run_index,
                            strawberry_id,
                        )
                    )
                    completed_cam = completion_forward(self.completion_model, partial_cam_ds)
                    std_out2 = np.zeros_like(completed_cam)
                    cc_cam = np.asarray(completed_cam)
                    completion_used = True
                else:
                    cc_cam = partial_cam_ds.copy()
                    std_out2 = None
                    completion_used = False
                self.get_logger().info(
                    "Scene run %d strawberry %s: completion finished." % (
                        scene_run_index,
                        strawberry_id,
                    )
                )

                if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                    cc_cam = cc_cam.T
                cc_cam = self._clean_cloud(cc_cam)
                if cc_cam.size == 0:
                    continue
                cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
                self._publish_cloud(cc_world, COMPLETED_TOPIC, frame_id=WORLD_FRAME, publisher=self.completed_pub)
                self._publish_cloud(
                    cc_cam,
                    "/completed_cloud_cam",
                    frame_id="shoulder_eye_camera",
                    publisher=self.completed_cam_pub,
                )

                if completion_used:
                    target_center = cc_world.mean(axis=0).astype(np.float32)

                with tempfile.TemporaryDirectory(prefix=f"ac_gom_{collection_id}_{strawberry_id}_") as temp_dir:
                    input_path = os.path.join(temp_dir, f"strawberry_{strawberry_id}_baseline.npz")
                    self._save_input_cloud(input_path, cc_cam, cc_world, std_out2)
                    self.get_logger().info(
                        "Scene run %d strawberry %s: running CGNet inference." % (
                            scene_run_index,
                            strawberry_id,
                        )
                    )

                    cgnet_inference(
                        GLOBAL_CONFIG,
                        CKPT_DIR,
                        input_paths=input_path,
                        local_regions=USE_COMPLETION,
                        filter_grasps=USE_COMPLETION,
                    )
                    prediction_path = self._find_prediction_path(input_path)
                    self._inject_std_out2(input_path, prediction_path)
                    self.get_logger().info(
                        "Scene run %d strawberry %s: CGNet prediction ready at %s." % (
                            scene_run_index,
                            strawberry_id,
                            prediction_path,
                        )
                    )

                    prediction = np.load(prediction_path, allow_pickle=True)
                    raw_grasps = prediction["pred_grasps_cam"].item().get(-1, [])
                    raw_scores = prediction["scores"].item().get(-1, np.array([]))
                    if len(raw_grasps) == 0:
                        continue
                    self.get_logger().info(
                        "Scene run %d strawberry %s: loaded %d raw grasps." % (
                            scene_run_index,
                            strawberry_id,
                            len(raw_grasps),
                        )
                    )

                    sigma_input = np.asarray(std_out2) if std_out2 is not None else None
                    if (
                        sigma_input is not None and
                        sigma_input.ndim == 2 and
                        sigma_input.shape[0] == 3 and
                        sigma_input.shape[1] != 3
                    ):
                        sigma_input = sigma_input.T
                    sigma, global_uncertainty = compute_sigma(sigma_input)
                    filter_cloud = np.asarray(prediction.get("pc_full", cc_cam), dtype=np.float32)
                    filter_start = time.perf_counter()
                    filtered_indices = filter_candidate_indices(
                        "no_dropout",
                        filter_cloud,
                        raw_grasps,
                        raw_scores,
                        sigma,
                        global_uncertainty,
                    )
                    self.get_logger().info(
                        "Scene run %d strawberry %s: geometric filtering finished in %.3fs." % (
                            scene_run_index,
                            strawberry_id,
                            time.perf_counter() - filter_start,
                        )
                    )
                    total_filtered_count = len(filtered_indices)
                    if self.max_grasps_per_strawberry > 0:
                        filtered_indices = filtered_indices[: self.max_grasps_per_strawberry]
                    if not filtered_indices:
                        continue
                    self.get_logger().info(
                        "Scene run %d strawberry %s: %d raw grasps, %d filtered grasps, executing %d." % (
                            scene_run_index,
                            strawberry_id,
                            len(raw_grasps),
                            total_filtered_count,
                            len(filtered_indices),
                        )
                    )

                    for filtered_index, original_index in enumerate(filtered_indices):
                        candidate = build_candidate_grasp(
                            filtered_index=filtered_index,
                            original_index=original_index,
                            raw_grasps=raw_grasps,
                            raw_scores=raw_scores,
                            pc_full=cc_cam,
                            sigma=sigma,
                            global_uncertainty=global_uncertainty,
                            rot_cam_to_world=rot_cam_to_world,
                            trans_cam_to_world=trans_cam_to_world,
                            target_center_world=target_center,
                        )
                        trial_id = (
                            f"{collection_id}_r{scene_run_index}"
                            f"_s{strawberry_id}_g{candidate.original_index}_c{self.execution_controller_id}"
                        )
                        execution_pose = candidate.execution_pose(target_center_world=target_center)
                        execution = None
                        execution_error = ""
                        try:
                            self.get_logger().info(
                                "Executing scene run %d strawberry %s grasp %d (%d/%d)." % (
                                    scene_run_index,
                                    strawberry_id,
                                    candidate.original_index,
                                    filtered_index + 1,
                                    len(filtered_indices),
                                )
                            )
                            self.get_logger().info(
                                "Execution pose for grasp %d: position=(%.4f, %.4f, %.4f)" % (
                                    candidate.original_index,
                                    execution_pose.position.x,
                                    execution_pose.position.y,
                                    execution_pose.position.z,
                                )
                            )
                            execution = self._execute_candidate(execution_pose, self.execution_controller_id)
                        except Exception as exc:
                            execution_error = str(exc)
                            self.get_logger().error(
                                "AC-GOM grasp execution failed for trial %s: %s" % (trial_id, exc)
                            )

                        writer.append_row(
                            self._build_dataset_row(
                                collection_id=collection_id,
                                strawberry_id=strawberry_id,
                                candidate=candidate,
                                execution_pose=execution_pose,
                                execution=execution,
                                execution_error=execution_error,
                            )
                        )
                        self.get_logger().info(
                            "Saved grasp dataset row %d for scene run %d strawberry %s grasp %d" % (
                                writer.row_count,
                                scene_run_index,
                                strawberry_id,
                                candidate.original_index,
                            )
                        )
            except Exception as exc:
                self.get_logger().error(
                    "Failed while processing scene run %d strawberry %s in collection %s: %s" % (
                        scene_run_index,
                        strawberry_id,
                        collection_id,
                        exc,
                    )
                )

    def _build_dataset_row(
        self,
        collection_id: str,
        strawberry_id: str,
        candidate,
        execution_pose,
        execution=None,
        execution_error: str = "",
    ) -> Dict:
        success = int(bool(getattr(execution, "success", False)))
        failed = int(not success)
        row = {
            "collection_id": collection_id,
            "strawberry_id": strawberry_id,
            "grasp_index": candidate.original_index,
            "cgnet_score": candidate.score,
            "success": success,
            "failed": failed,
            "collision": int(getattr(execution, "collision", False)),
            "neighbor_collision": int(getattr(execution, "neighbor_collision", False)),
            "planning_success": int(getattr(execution, "planning_success", False)),
            "executed": int(getattr(execution, "executed", False)),
            "failure_reason": getattr(execution, "failure_reason", "") or execution_error,
            "grasp_center_world_x": float(candidate.grasp_world[0, 3]),
            "grasp_center_world_y": float(candidate.grasp_world[1, 3]),
            "grasp_center_world_z": float(candidate.grasp_world[2, 3]),
            "quat_x": float(execution_pose.orientation.x),
            "quat_y": float(execution_pose.orientation.y),
            "quat_z": float(execution_pose.orientation.z),
            "quat_w": float(execution_pose.orientation.w),
        }
        return row

    def _save_input_cloud(self, input_path: str, pc_cam: np.ndarray, pc_world: np.ndarray, std_out2: Optional[np.ndarray]) -> None:
        if std_out2 is None:
            np.savez(input_path, pc_full=pc_cam, pc_full_world=pc_world)
            return

        sigma = np.asarray(std_out2)
        if sigma.ndim == 2 and sigma.shape[0] == 3 and sigma.shape[1] != 3:
            sigma = sigma.T
        np.savez(input_path, pc_full=pc_cam, pc_full_world=pc_world, std_out2=sigma)

    def _find_prediction_path(self, input_path: str) -> str:
        basename = os.path.basename(input_path).replace(".npz", "")
        direct = os.path.join("results", f"predictions_{basename}.npz")
        if os.path.exists(direct):
            return direct

        matches = sorted(glob.glob(os.path.join("results", f"*{basename}*.npz")))
        if not matches:
            raise FileNotFoundError(f"No GraspNet prediction file found for {input_path}")
        return matches[-1]

    def _inject_std_out2(self, input_path: str, prediction_path: str) -> None:
        input_data = np.load(input_path, allow_pickle=True)
        if "std_out2" not in input_data:
            return
        pred_data = np.load(prediction_path, allow_pickle=True)
        combined = {key: pred_data[key] for key in pred_data.files}
        combined["std_out2"] = input_data["std_out2"]
        np.savez(prediction_path, **combined)

    def _compute_dropout_metric(
        self,
        partial_cam_ds: np.ndarray,
        rot_cam_to_world: np.ndarray,
        trans_cam_to_world: np.ndarray,
        input_path: str,
    ) -> Dict[str, float]:
        metric = {
            "mean_eps": float("nan"),
            "std_eps": float("nan"),
            "LCB_fruit": float("nan"),
        }
        if GRASP_SELECTION_MODE.lower() != "dropout" or not USE_COMPLETION or self.completion_model is None:
            return metric

        confidence_z = dropout_confidence_from_occlusion(leaf_coverage)
        temp_input_files: List[str] = []
        prediction_paths: List[str] = []

        try:
            for sample_idx in range(self.dropout_mc_samples):
                self._empty_cuda_cache()
                completed_cam, std_out2 = self.completion_model.complete(partial_cam_ds)
                cc_cam = self._clean_cloud(np.asarray(completed_cam))
                if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                    cc_cam = cc_cam.T
                cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
                temp_input_path = input_path.replace(".npz", f"_mc_{sample_idx}.npz")
                self._save_input_cloud(temp_input_path, cc_cam, cc_world, std_out2)
                temp_input_files.append(temp_input_path)

                cgnet_inference(
                    GLOBAL_CONFIG,
                    CKPT_DIR,
                    input_paths=temp_input_path,
                    local_regions=True,
                    filter_grasps=True,
                )
                prediction_path = self._find_prediction_path(temp_input_path)
                self._inject_std_out2(temp_input_path, prediction_path)
                prediction_paths.append(prediction_path)

            if not prediction_paths:
                return metric

            metric = lcb_for_one_fruit(
                prediction_paths,
                front_axis=np.array([0.0, 0.0, 1.0], dtype=np.float32),
                lcb_confidence=confidence_z,
            )
            return {
                "mean_eps": float(metric["mean_eps"]),
                "std_eps": float(metric["std_eps"]),
                "LCB_fruit": float(metric["LCB_fruit"]),
            }
        finally:
            for temp_input_path in temp_input_files:
                if os.path.exists(temp_input_path):
                    os.remove(temp_input_path)
            for prediction_path in prediction_paths:
                if os.path.exists(prediction_path):
                    os.remove(prediction_path)

    def _execute_candidate(self, pose, controller_id: int):
        request = ExecuteAcGomTrial.Request()
        request.grasp_pose = pose
        request.controller_id = controller_id
        future = self.execution_client.call_async(request)
        while rclpy.ok() and not future.done():
            time.sleep(0.05)
        if future.result() is None:
            raise RuntimeError(f"AC-GOM execution service failed for controller {controller_id}")
        return future.result()


def main(args=None):
    rclpy.init(args=args)
    node = AcGomDatasetGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if rclpy.ok():
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
