'''
- (centroid, partial) nothing: partial pcl -> centroid grasp        
baseline, USE_COMPLETION = False, USE_GRASPNET = False

- (cgnet, partial) no completion: 
baseline, USE_COMPLETION = False, USE_GRASPNET = True

- (cgnet+geom, partial) no completion, geom filtering: 
no_dropout, USE_COMPLETION = False, USE_GRASPNET = True



- (centroid, completed) no graspnet: 
baseline, USE_COMPLETION = True, USE_GRASPNET = False

- (centroid+unc, completed) no graspnet, unc filtering: 
dropout, USE_COMPLETION = True, USE_GRASPNET = False


USE_COMPLETION = True, USE_GRASPNET = True
- cgnet (complete): 
no filtering (baseline)
- cgnet+geom (complete)
no dropout
- uncle-grasp
dropout



Ville: 
GRASP_SELECTION_MODE = "ville"
MODEL_NAME = "PointAttN_baseline_cd_matching_f1_MC"
COMPLETION_CKPT = one of the no dropout ckpts
USE_COMPLETION = True
USE_GRASPNET = True
'''


import contextlib
import os
from .model_runtime import (
    CKPT_DIR,
    COMPLETION_CKPT,
    DROPOUT_USE_OPTIMIZATION,
    GLOBAL_UNCERTAINTY_THRESHOLD,
    GLOBAL_CONFIG,
    GRASP_SELECTION_MODE,
    LEAF_COVERAGE as leaf_coverage,
    LEAF_THICKNESS as leaf_thickness,
    MC_SAMPLES,
    MODEL_NAME,
    LOCAL_UNCERTAINTY_THRESHOLD,
    POINTATTN_CONFIG,
    RANDOM_SEED,
    USE_COMPLETION,
    USE_GRASPNET,
    cgnet_inference,
)



import numpy as np
import torch
import sys, glob
import random
import time
import rclpy
from rclpy.node import Node
import rclpy.time
from sensor_msgs.msg import Image, PointCloud2
from vision_msgs.msg import Detection3DArray, Detection3D
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped, Point
from std_msgs.msg import Header, ColorRGBA
from custom_srvs.srv import Detection3dArray as ServiceDetection3dArray
from cv_bridge import CvBridge
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import scipy.spatial.transform as Transform
from scipy.spatial import cKDTree
import cv2
import ros2_numpy as rnp
from scipy.spatial.transform import Rotation as R
import open3d as o3d

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


def completion_forward(
    model,
    partial_cloud: np.ndarray,
    *,
    stochastic: bool = False,
) -> np.ndarray:
    """Run one PointAttN pass, explicitly controlling MC-dropout state."""
    point_tensor = torch.as_tensor(partial_cloud, dtype=torch.float32, device=model.device)
    point_tensor = point_tensor.unsqueeze(0).transpose(2, 1)
    dropout_modules = [module for module in model.net.modules() if isinstance(module, torch.nn.Dropout)]
    previous_states = [module.training for module in dropout_modules]
    if stochastic:
        for module in dropout_modules:
            module.train()
    else:
        for module in dropout_modules:
            module.eval()
    try:
        with torch.no_grad():
            prediction = model.net(point_tensor, None, is_training=False)["out2"][0]
    finally:
        for module, was_training in zip(dropout_modules, previous_states):
            module.train(was_training)
    return prediction.detach().cpu().numpy()


def align_completion_samples(
    samples: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Nearest-neighbor align MC outputs to sample zero, then compute mean/std."""
    if len(samples) < 2:
        raise ValueError("At least two completion samples are required")
    reference = np.asarray(samples[0], dtype=np.float32)
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError(f"Expected Nx3 completion points, got {reference.shape}")
    aligned = [reference]
    for sample in samples[1:]:
        points = np.asarray(sample, dtype=np.float32)
        if points.shape != reference.shape:
            raise ValueError("PointAttN completion samples have inconsistent shapes")
        nearest = cKDTree(points).query(reference, k=1)[1]
        aligned.append(points[nearest])
    stack = np.stack(aligned, axis=0)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), aligned

try:
    from sensor_msgs_py import point_cloud2 as pc2
except Exception:
    import sensor_msgs_py.point_cloud2 as pc2

# === GraspNet + Completion imports ===
# === Topic names ===
PARTIAL_TOPIC  = "/partial_cloud"
COMPLETED_TOPIC = "/completed_cloud"
WORLD_FRAME = "world"

# === Number of strawberries to attempt (fraction of total strawberries: 5) === 
# coverage_levels = [i / 10.0 for i in range(1, 11)]  # 0.1 .. 1.0
# coverage = random.choice(coverage_levels)
coverage = 1.0 #0.2, 0.4, 0.6, 0.8, 1.0


# === Dropout threshold adaptation ===
def dropout_confidence_from_occlusion(leaf_cov: float,
                                      min_cov: float = 0.0,
                                      max_cov: float = 0.4,
                                      min_z: float = 0.75,
                                      max_z: float = 1.28) -> float:
    """
    Map current synthetic occlusion coverage into an LCB confidence factor.

    Lower occlusion should be easier, so we relax the z-score used in the LCB
    test. Higher occlusion sticks to the original 90% confidence (z≈1.28).
    """
    cov = float(np.clip(leaf_cov, min_cov, max_cov))
    if max_cov <= min_cov + 1e-6:
        return max_z
    frac = (cov - min_cov) / (max_cov - min_cov)
    return min_z + frac * (max_z - min_z)



def create_leaf_occlusion(points, leaf_coverage=leaf_coverage, leaf_thickness=leaf_thickness):
    """
    Apply a side leaf-shaped occlusion to the strawberry point cloud.
    """
    if points is None or len(points) == 0:
        return points
    if leaf_coverage <= 0 or leaf_thickness <= 0:
        return points

    occluded_points = points.copy()
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)
    diag_size = np.linalg.norm(max_coords - min_coords)

    # Randomly choose which side the leaf attaches to (x or y direction, ±)
    side_axis = np.random.choice([0, 1])  # 0 -> X, 1 -> Y
    side_sign = np.random.choice([-1, 1])

    # Leaf center near the side
    leaf_center = np.array([
        max_coords[0] if (side_axis == 0 and side_sign > 0) else 
        min_coords[0] if (side_axis == 0) else (min_coords[0] + max_coords[0]) / 2,
        
        max_coords[1] if (side_axis == 1 and side_sign > 0) else 
        min_coords[1] if (side_axis == 1) else (min_coords[1] + max_coords[1]) / 2,
        
        (min_coords[2] + max_coords[2]) / 2  # around middle in Z
    ])

    # Normal pointing inward
    normal = np.zeros(3)
    normal[side_axis] = -side_sign

    # Leaf plane axes
    if side_axis == 0:
        axis1, axis2 = np.array([0, 1, 0]), np.array([0, 0, 1])
    else:
        axis1, axis2 = np.array([1, 0, 0]), np.array([0, 0, 1])

    # Elliptical footprint
    major = diag_size * leaf_coverage
    minor = major * 0.4

    rel = occluded_points - leaf_center
    d_normal = rel @ normal
    u = rel @ axis1
    v = rel @ axis2

    inside_leaf = (u / major) ** 2 + (v / minor) ** 2 <= 1
    inside_thickness = np.abs(d_normal) <= leaf_thickness
    mask = ~(inside_leaf & inside_thickness)

    occluded_points = occluded_points[mask]
    return occluded_points


class RGBDSubscriber(Node):
    def __init__(self, node_name='strawberry_detector', enable_detection_service=True):
        super().__init__(node_name)

        # === Publishers ===
        self.publisher_ = self.create_publisher(Detection3DArray, '/grasp_poses', 10)
        self.partial_pub = self.create_publisher(PointCloud2, PARTIAL_TOPIC, 10)
        self.completed_pub = self.create_publisher(PointCloud2, COMPLETED_TOPIC, 10)
        self.partial_cam_pub = self.create_publisher(PointCloud2, "/partial_cloud_cam", 10)
        self.completed_cam_pub = self.create_publisher(PointCloud2, "/completed_cloud_cam", 10)
        self.full_cloud_pub = self.create_publisher(PointCloud2, "/input_cloud_world", 10)
        self.grasp_marker_pub = self.create_publisher(MarkerArray, "/grasp_axes", 10)
        self.grasp_axis_length = 0.05
        # self.centroid_depth_offset = 0.05  # shift centroid deeper along world Z
# # TRY FRONT AXIS FILTERING
        # self.grasp_candidates_pub = self.create_publisher(MarkerArray, "/grasp_candidates", 10)
        # self.grasp_candidate_length = 0.08 

        # === Subscriptions ===
        # sim topics
        self.rgb_sub = self.create_subscription(Image, '/shoulder_eye/rgb', self.image_callback, 1)  
        self.depth_sub = self.create_subscription(Image, '/shoulder_eye/depth', self.depth_callback, 1)  
        self.pc_sub = self.create_subscription(PointCloud2, '/shoulder_eye/pointcloud', self.pointcloud_callback, 1)  
        # real topics
        # self.rgb_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 1)  
        # self.rgb_sub = self.create_subscription(Image, '/camera/camera/color/image_rect_raw', self.image_callback, 1)  
        # self.depth_sub = self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self.depth_callback, 1) 
        # self.pc_sub = self.create_subscription(PointCloud2, '/camera/camera/depth/color/points', self.pointcloud_callback, 1)  
        '''
        ros2 launch realsense2_camera rs_launch.py \
            pointcloud.enable:=true \
            align_depth.enable:=true \
            pointcloud.ordered_pc:=true \
            pointcloud.topic_name:=shoulder_eye/pointcloud
        '''

        self.bridge = CvBridge()
        self.rgb = None
        self.depth = None
        self.cloud_xyz = None                   # (H, W, 3) in WORLD frame
        self.cloud_cam_xyz = None               # (H, W, 3) in camera frame
        self.transform: TransformStamped = None
        self.last_rgb_header = None
        self.last_cloud_time = None             # Track pointcloud freshness
        # Default RealSense dimensions (will be updated when RGB image arrives)
        self.height = 480
        self.width = 640
        self.warned_unorganized_cloud = False

        # === YOLO + SAM setup ===
        from ultralytics import YOLO
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from ament_index_python.packages import get_package_share_directory

        self.model_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.model_device.startswith("cuda"):
            self.get_logger().info("Using CUDA for detector-side models.")
        else:
            self.get_logger().warn("CUDA unavailable. Falling back to CPU for detector-side models.")

        package_share_directory = get_package_share_directory('strawberry_detector')
        model_path = os.path.join(package_share_directory, 'yolo_model.pt')
        self.yolo_model = YOLO(model_path)
        checkpoint = os.path.join(package_share_directory, "sam2_hiera_small.pt")
        model_cfg = "sam2_hiera_s.yaml"
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=self.model_device))

        # === TF listener ===
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # === Completion model ===
        config_path = POINTATTN_CONFIG
        ckpt_path   = COMPLETION_CKPT
        model_name  = MODEL_NAME
        if USE_COMPLETION:
            try:
                from Uncertainty_aware_grasping_ros.PointAttN_Modified_uncertainty.test_pcn_MC import CompletionModel

                self.completion_model = CompletionModel(
                    config_path,
                    ckpt_path,
                    model_name,
                    device=self.model_device,
                )
                if GRASP_SELECTION_MODE.lower() not in {"dropout", "ville"}:
                    for module in self.completion_model.net.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.eval()
                self.get_logger().info("✅ PointAttN completion model loaded.")
            except Exception as exc:
                self.get_logger().error(f"Completion model failed to load: {exc}")
                raise RuntimeError(
                    f"Configured PointAttN model could not be loaded from {ckpt_path}"
                ) from exc
        else:
            self.completion_model = None
            self.get_logger().info("ℹ️ Completion disabled via USE_COMPLETION flag; will use partial clouds for GraspNet.")

        self.get_logger().info('Detector node has been started.')

        # === Service ===
        self.detection_service = None
        if enable_detection_service:
            self.detection_service = self.create_service(
                ServiceDetection3dArray,
                'strawberry_detection',
                self.handle_detection_request)

    def _empty_cuda_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _autocast_context(self):
        if self.model_device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # --------------------------- small helpers -----------------------------

    def _clean_cloud(self, pts: np.ndarray) -> np.ndarray:
        """Filter NaN/Inf, clip extreme outliers, ensure Nx3 float32, contiguous."""
        pts = np.asarray(pts)
        if pts.ndim == 3 and pts.shape[2] == 3:
            pts = pts.reshape(-1, 3)
        elif pts.ndim == 2 and pts.shape[0] == 3 and pts.shape[1] != 3:
            pts = pts.T

        pts = pts.astype(np.float32, copy=False)
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if pts.size == 0:
            return pts

        # clip 3σ about median (robust)
        med = np.median(pts, axis=0)
        dev = np.median(np.abs(pts - med), axis=0) + 1e-6
        z = np.abs(pts - med) / (3.0 * dev)
        pts = pts[(z < 1.0).all(axis=1)]

        # auto-scale mm -> m if obviously huge
        max_abs = np.max(np.abs(pts)) if pts.size else 0.0
        if max_abs > 10.0:  # bigger than 10 meters is suspicious
            self.get_logger().warn("📏 Detected large coordinates — assuming millimeters; scaling 1/1000.")
            pts = pts / 1000.0

        return np.ascontiguousarray(pts, dtype=np.float32)

    def _log_bounds(self, name: str, pts: np.ndarray):
        if pts.size == 0:
            self.get_logger().warn(f"{name}: EMPTY")
            return
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        self.get_logger().info(
            f"{name} bounds: x[{mins[0]:.3f},{maxs[0]:.3f}] "
            f"y[{mins[1]:.3f},{maxs[1]:.3f}] z[{mins[2]:.3f},{maxs[2]:.3f}] (N={pts.shape[0]})"
        )

    def _publish_cloud(self, pts: np.ndarray, topic: str, frame_id: str = WORLD_FRAME, publisher=None):
        """Publish Nx3 cloud to RViz."""
        if pts.size == 0:
            self.get_logger().warn(f"[RViz] {topic}: empty cloud")
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = frame_id
        msg = pc2.create_cloud_xyz32(header, pts.tolist())
        if publisher is not None:
            pub = publisher
        else:
            pub = self.partial_pub if topic == PARTIAL_TOPIC else self.completed_pub
        pub.publish(msg)
        # self.get_logger().info(f"[RViz] Published {pts.shape[0]} pts on {topic}")


    def _publish_completion_poses(self, completed_centroids, stamp):
        """Publish spheres at completion model centroids."""
        if not completed_centroids:
            return
        
        marker_array = MarkerArray()
        for i, centroid in enumerate(completed_centroids):
            marker = Marker()
            marker.header.frame_id = WORLD_FRAME
            marker.header.stamp = stamp
            marker.ns = "completion_poses"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            
            # Position
            marker.pose.position.x = float(centroid[0])
            marker.pose.position.y = float(centroid[1])
            marker.pose.position.z = float(centroid[2])
            marker.pose.orientation.w = 1.0
            
            # Scale (slightly larger)
            marker.scale.x = marker.scale.y = marker.scale.z = 0.035
            
            # Color (orange for completion)
            marker.color.r = 1.0
            marker.color.g = 0.5
            marker.color.b = 0.0
            marker.color.a = 0.8
            
            marker_array.markers.append(marker)
        
        # self.completion_poses_pub.publish(marker_array)
        self.get_logger().info(f"🔶 Published {len(completed_centroids)} completion pose markers (orange spheres)")

    def _empty_detection_msg(self):
        msg = Detection3DArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = WORLD_FRAME
        return msg

    def handle_detection_request(self, request: ServiceDetection3dArray.Request,
                                 response: ServiceDetection3dArray.Response):
        self.get_logger().info("🔔 Detection service called")
        
        # Check data freshness (within last 2 seconds)
        if self.last_cloud_time is not None:
            age = (self.get_clock().now() - self.last_cloud_time).nanoseconds / 1e9
            self.get_logger().info(f"📊 Data age: {age:.2f}s")
            if age > 2.0:
                self.get_logger().warn(f"⚠️ Data is STALE ({age:.1f}s old). Skipping detection.")
                response.detections = self._empty_detection_msg()
                return response
        else:
            self.get_logger().warn("⚠️ No pointcloud data received yet")
        
        detection_msg = self.process_image_callback()
        response.detections = detection_msg
        self.get_logger().info(f"✅ Service returning {len(detection_msg.detections)} detections")
        return response

    # ----------------------------------------------------------------------
    def process_image_callback(self):
        if self.rgb is None or self.cloud_xyz is None or self.transform is None:
            self.get_logger().warn("⚠️ Missing sensor data (RGB/cloud/TF). Skipping detection.")
            return self._empty_detection_msg()

        try:
            self.get_logger().info("Processing new RGB-D frame for strawberry detection...")
            transform = self.transform
            rot_cam_to_world = Transform.Rotation.from_quat([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ]).as_matrix()
            trans_cam_to_world = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ], dtype=np.float32)
            self.get_logger().info(
                f"TF cam->world translation: {trans_cam_to_world}, "
                f"rotation matrix first row: {rot_cam_to_world[0]}"
            )

            rgb_image = self.rgb
            centers, sizes, segmented_world, segmented_cam = self.get_strawberry_locations(rgb_image)
            if centers is None or len(centers) == 0 or segmented_world is None:
                return self._empty_detection_msg()

            total_strawberries = len(centers)
            self.get_logger().info(f"N (visible strawberries) = {total_strawberries}")
            self.get_logger().info(f"Sampling coverage level: {int(coverage * 100)}% of N")

            keep_count = max(1, int(round(coverage * total_strawberries)))
            keep_count = min(keep_count, total_strawberries)
            selected_indices = random.sample(range(total_strawberries), keep_count)
            selected_indices.sort()

            def select_by_indices(sequence):
                return [sequence[i] for i in selected_indices]

            centers = select_by_indices(centers)
            sizes = select_by_indices(sizes)
            segmented_world = select_by_indices(segmented_world)
            segmented_cam = select_by_indices(segmented_cam)

            centers_arr = np.array(centers)
            ordered_indices = list(np.argsort(np.linalg.norm(centers_arr, axis=1)))
            detections_msg = Detection3DArray()
            detections_msg.header.frame_id = WORLD_FRAME
            detections_msg.header.stamp = (
                self.last_rgb_header.stamp if self.last_rgb_header else self.get_clock().now().to_msg()
            )

            # Collect all final poses for visualization
            final_poses = []
            completion_centroids = []

            for rank, idx in enumerate(ordered_indices, start=1):
                strawberry_start = time.perf_counter()
                mode_label = GRASP_SELECTION_MODE.lower()

                def log_strawberry_timing(status: str) -> None:
                    elapsed = time.perf_counter() - strawberry_start
                    self.get_logger().info(
                        f"[Timing] Strawberry {rank}/{len(ordered_indices)} {status} "
                        f"in {elapsed:.3f}s (mode={mode_label})"
                    )

                target_center = centers_arr[idx]
                self.get_logger().info(f"▶ Processing strawberry {rank}/{len(ordered_indices)} at {target_center}")

                partial_world = np.asarray(segmented_world[idx], dtype=np.float32)
                partial_world = self._clean_cloud(partial_world)
                if partial_world.size == 0:
                    self.get_logger().warn("Segmented point cloud is empty after cleaning; skipping completion.")
                    log_strawberry_timing("skipped (empty segmented cloud)")
                    continue

                
                # # --- Visualize occluded cloud in Open3D ---
                # try:
                #     pcd_before = o3d.geometry.PointCloud()
                #     pcd_before.points = o3d.utility.Vector3dVector(partial_world[:partial_world_before])
                #     pcd_before.paint_uniform_color([0.2, 0.8, 0.2])  # green: before occlusion

                #     pcd_after = o3d.geometry.PointCloud()
                #     pcd_after.points = o3d.utility.Vector3dVector(partial_world)
                #     pcd_after.paint_uniform_color([1.0, 0.0, 0.0])   # red: after occlusion

                #     o3d.visualization.draw_geometries(
                #         [pcd_before, pcd_after],
                #         window_name=f"Leaf Occlusion (coverage={leaf_coverage:.2f})",
                #         width=800, height=600
                #     )
                # except Exception as exc:
                #     self.get_logger().warn(f"[Open3D] Failed to visualize occluded cloud: {exc}")









                # Derive camera points from the same world-point array so the
                # subsequent synthetic occlusion mask applies to both frames.
                partial_cam = self._clean_cloud(
                    (partial_world - trans_cam_to_world) @ rot_cam_to_world
                )
                partial_cam_before = len(partial_cam)
                partial_cam = create_leaf_occlusion(
                    partial_cam,
                    leaf_coverage=leaf_coverage,
                    leaf_thickness=leaf_thickness,
                )
                self.get_logger().info(
                    f"Applied synthetic leaf occlusion in camera frame: "
                    f"{partial_cam_before} → {len(partial_cam)} points "
                    f"(alpha={leaf_coverage:.2f})"
                )
                partial_world = (partial_cam @ rot_cam_to_world.T) + trans_cam_to_world

                self._log_bounds("Partial (segmented before completion)", partial_world)
                if partial_cam.size:
                    mins = partial_cam.min(axis=0)
                    maxs = partial_cam.max(axis=0)
                    self.get_logger().info(
                        f"Partial cam-frame bounds: x[{mins[0]:.3f},{maxs[0]:.3f}] "
                        f"y[{mins[1]:.3f},{maxs[1]:.3f}] z[{mins[2]:.3f},{maxs[2]:.3f}]"
                    )
                    cent_cam = partial_cam.mean(axis=0)
                    cent_world = partial_world.mean(axis=0)
                    self.get_logger().info(
                        f"Partial centroids — cam: {cent_cam}, world: {cent_world}"
                    )

                self._publish_cloud(partial_world, PARTIAL_TOPIC, frame_id=WORLD_FRAME, publisher=self.partial_pub)
                self._publish_cloud(
                    partial_cam,
                    "/partial_cloud_cam",
                    frame_id="shoulder_eye_camera", # sim topic
                    # frame_id="camera_link", # real topic
                    publisher=self.partial_cam_pub
                )

                max_points = 8192
                if partial_cam.shape[0] > max_points:
                    sample_idx = np.random.choice(partial_cam.shape[0], max_points, replace=False)
                    partial_cam_ds = partial_cam[sample_idx]
                else:
                    partial_cam_ds = partial_cam.copy()
                self.get_logger().info(
                    f"Downsampled partial camera-frame cloud to {partial_cam_ds.shape[0]} points for completion"
                )

                self._empty_cuda_cache()
                # Optionally run completion model. If disabled, use the partial cloud directly.
                if USE_COMPLETION and self.completion_model is not None:
                    self.get_logger().info("Running PointAttN completion model...")
                    completion_start = time.perf_counter()
                    completed_cam = completion_forward(
                        self.completion_model,
                        partial_cam_ds,
                        stochastic=GRASP_SELECTION_MODE.lower() == "ville",
                    )
                    std_out2 = np.zeros_like(completed_cam)
                    completion_time = time.perf_counter() - completion_start
                    self.get_logger().info(f"[Timing] Completion inference (baseline): {completion_time:.3f}s")
                    cc_cam = np.asarray(completed_cam)
                    completion_used = True
                else:
                    # Completion disabled or model unavailable: use the partial (downsampled) camera cloud
                    self.get_logger().info("Skipping completion model — using partial camera cloud as completed cloud.")
                    cc_cam = partial_cam_ds.copy()
                    std_out2 = None
                    completion_used = False
                if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                    cc_cam = cc_cam.T
                cc_cam = self._clean_cloud(cc_cam)
                cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
                self.get_logger().info(f"Completed cloud shape (camera frame): {cc_cam.shape}")
                self._log_bounds("Completed (world frame)", cc_world)
                if cc_cam.size:
                    cent_cc_cam = cc_cam.mean(axis=0)
                    cent_cc_world = cc_world.mean(axis=0)
                    self.get_logger().info(
                        f"Completed centroids — cam: {cent_cc_cam}, world: {cent_cc_world}"
                    )

                self._publish_cloud(cc_world, COMPLETED_TOPIC, frame_id=WORLD_FRAME, publisher=self.completed_pub)
                self._publish_cloud(
                    cc_cam,
                    "/completed_cloud_cam",
                    frame_id="shoulder_eye_camera", # sim topic
                    # frame_id="camera_link", # real topic
                    publisher=self.completed_cam_pub
                )

                # Collect completion centroid and update target center only if completion was used
                if completion_used:
                    completion_centroid = cc_world.mean(axis=0)
                    completion_centroids.append(completion_centroid)
                    # Update target_center to use completed strawberry center instead of partial
                    target_center = completion_centroid
                    self.get_logger().info(f"🎯 Updated target center from partial {centers_arr[idx]} to completed {target_center}")
                else:
                    # Keep original partial target center when completion is disabled
                    self.get_logger().info("ℹ️ Completion disabled — keeping original partial target center for GraspNet selection")


                # --- Visualize completion result alongside partial input ---
                # try:
                #     pcd_partial = o3d.geometry.PointCloud()
                #     pcd_partial.points = o3d.utility.Vector3dVector(partial_world)
                #     pcd_partial.paint_uniform_color([0.1, 0.6, 1.0])  # blue-ish: partial

                #     pcd_completed = o3d.geometry.PointCloud()
                #     pcd_completed.points = o3d.utility.Vector3dVector(cc_world)
                #     pcd_completed.paint_uniform_color([1.0, 0.5, 0.0])  # orange: completed

                #     o3d.visualization.draw_geometries(
                #         [pcd_partial, pcd_completed],
                #         window_name=f"Completion Result (strawberry {rank})",
                #         width=900,
                #         height=700
                #     )
                # except Exception as exc:
                #     self.get_logger().warn(f"[Open3D] Failed to visualize completion: {exc}")



                npy_path = f"/tmp/strawberry_{rank}.npz"
                if std_out2 is None:
                    np.savez(npy_path, pc_full=cc_cam, pc_full_world=cc_world)
                else:
                    s = np.asarray(std_out2)
                    if s.ndim == 2 and s.shape[0] == 3 and s.shape[1] != 3:
                        s = s.T
                    np.savez(npy_path, pc_full=cc_cam, pc_full_world=cc_world, std_out2=s)
                self.get_logger().info(f"✅ verifying saved file: {npy_path} → keys: {np.load(npy_path).files}")

                self._empty_cuda_cache()
                # If GraspNet is disabled for ablation, use centroid pose directly
                if not USE_GRASPNET:
                    self.get_logger().info("⚙️ GraspNet disabled (ablation) — creating centroid-based detection")
                    # Build detection at target_center (use original partial center if completion disabled)
                    stamp = detections_msg.header.stamp
                    det = Detection3D()
                    det.header.stamp = stamp
                    det.header.frame_id = WORLD_FRAME
                    # Use target_center (already set to completion centroid if completion used,
                    # otherwise original partial centroid)
                    det.bbox.center.position.x = float(target_center[0])
                    det.bbox.center.position.y = float(target_center[1])
                    det.bbox.center.position.z = float(target_center[2])
                    # Set fixed orientation (quaternion provided in request)
                    det.bbox.center.orientation.w = 0.7071068
                    det.bbox.center.orientation.x = 0.7071068
                    det.bbox.center.orientation.y = 0.0
                    det.bbox.center.orientation.z = 0.0
                    det.bbox.size.x = det.bbox.size.y = det.bbox.size.z = 0.05
                    detections_msg.detections.append(det)

                    # Create a 4x4 final_pose for visualization (rotation from same quaternion)
                    qx, qy, qz, qw = 0.7071068, 0.0, 0.0, 0.7071068
                    rot_mat = R.from_quat([qx, qy, qz, qw]).as_matrix()
                    final_world = np.eye(4, dtype=np.float32)
                    final_world[:3, :3] = rot_mat
                    final_world[:3, 3] = np.asarray(target_center, dtype=np.float32)
                    final_poses.append(final_world)
                    self.get_logger().info("🍓 Centroid grasp appended (no GraspNet)")
                    # skip GraspNet/post-selection entirely for this strawberry
                    log_strawberry_timing("completed (centroid ablation)")
                    continue
                else:
                    graspnet_start = time.perf_counter()
                    cgnet_inference(
                        GLOBAL_CONFIG,
                        CKPT_DIR,
                        input_paths=npy_path,
                        local_regions=USE_COMPLETION,
                        filter_grasps=USE_COMPLETION,
                    )
                    graspnet_time = time.perf_counter() - graspnet_start
                    self.get_logger().info(f"[Timing] GraspNet inference (baseline): {graspnet_time:.3f}s")

                # ============================================================
                # 🔹 Grasp Selection Switch: baseline / no_dropout / dropout
                # ============================================================
                front_axis = np.array([0, 0, 1])  # adjust for your camera frame
                front_dot_thresh = 0.7

                # -------- DROP-OUT MODE -------------------------------------------------
                if GRASP_SELECTION_MODE.lower() == "dropout":
                    mode_start = time.perf_counter()
                    from .algo_dropout import (
                        lcb_for_one_fruit,
                        filter_grasps_dropout,
                    )
                    
                    # NOTE: The baseline completion is already saved above at npy_path
                    # This creates: /tmp/strawberry_{rank}.npz -> results/predictions_strawberry_{rank}.npz
                    # The baseline prediction file is preserved for comparison/analysis
                    baseline_pred_name = os.path.basename(npy_path).replace('.npz', '')
                    baseline_pred_path = f"results/predictions_{baseline_pred_name}.npz"
                    self.get_logger().info(f"[Dropout] Baseline completion saved to: {npy_path}")
                    self.get_logger().info(f"[Dropout] Baseline prediction file: {baseline_pred_path}")
                    
                    # If completion is disabled, there's no point in running MC-completion.
                    # Fall back to using the baseline prediction produced earlier.
                    if not USE_COMPLETION:
                        # Completion disabled — use the GraspNet prediction produced from the
                        # saved partial cloud (i.e. the results file created by the earlier cgnet_inference call).
                        self.get_logger().info("[Dropout] Completion disabled — using GraspNet prediction from partial cloud (no MC).")
                        expected_pred = os.path.basename(npy_path).replace(".npz", "")
                        matching = sorted(glob.glob(f"results/*{expected_pred}*.npz"))
                        if not matching:
                            self.get_logger().warn(f"[Dropout] No prediction file found for {expected_pred}")
                            self.get_logger().info(
                                f"[Timing] Mode dropout (missing baseline pred): {time.perf_counter() - mode_start:.3f}s"
                            )
                            log_strawberry_timing("skipped (missing baseline prediction)")
                            continue
                        latest_pred = matching[-1]
                        try:
                            # inject std_out2 from npy if present (same behavior as other branches)
                            src_data = np.load(npy_path, allow_pickle=True)
                            if "std_out2" in src_data:
                                dst_data = np.load(latest_pred, allow_pickle=True)
                                combined = {k: dst_data[k] for k in dst_data.files}
                                combined["std_out2"] = src_data["std_out2"]
                                np.savez(latest_pred, **combined)

                            detection, final_pose = self._build_grasp_detection(
                                latest_pred,
                                self.transform,
                                detections_msg.header.stamp,
                                target_center=target_center,
                                override_grasps=None,
                            )
                            if detection:
                                detections_msg.detections.append(detection)
                                final_poses.append(final_pose)
                                self.get_logger().info("🍓 Reliable fruit → detection appended (dropout fallback)")
                        except Exception as exc:
                            self.get_logger().warn(f"[Dropout] Failed to build detection from GraspNet prediction: {exc}")
                        self.get_logger().info(
                            f"[Timing] Mode dropout (fallback): {time.perf_counter() - mode_start:.3f}s"
                        )
                        continue

                    num_completion_samples = MC_SAMPLES
                    # self.get_logger().info(f"Running completion model for {num_completion_samples} MC samples...")
                    confidence_z = dropout_confidence_from_occlusion(leaf_coverage)

                    mc_prediction_paths = []
                    temp_input_files = []
                    mc_completed_clouds = []
                    mc_completion_time = 0.0
                    mc_graspnet_time = 0.0

                    try:
                        for i in range(num_completion_samples):
                            # self.get_logger().info(f"  - MC Completion Sample {i+1}/{num_completion_samples}")
                            self._empty_cuda_cache()
                            
                            # 1. Run completion model
                            mc_completion_start = time.perf_counter()
                            completed_cam = completion_forward(
                                self.completion_model,
                                partial_cam_ds,
                                stochastic=True,
                            )
                            mc_completion_time += time.perf_counter() - mc_completion_start
                            cc_cam = np.asarray(completed_cam, dtype=np.float32)
                            if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                                cc_cam = cc_cam.T
                            if cc_cam.ndim != 2 or cc_cam.shape[1] != 3 or not np.isfinite(cc_cam).all():
                                raise ValueError(f"Invalid MC completion point cloud shape/data: {cc_cam.shape}")
                            mc_completed_clouds.append(cc_cam)

                        mc_mean_cloud, mc_std_out2, aligned_mc_clouds = align_completion_samples(mc_completed_clouds)

                        # 3. Run grasp inference once per completion and attach variability
                        # estimated across the K aligned completions, not an inner 60-pass average.
                        for sample_index, aligned_cloud in enumerate(aligned_mc_clouds):
                            aligned_world = (aligned_cloud @ rot_cam_to_world.T) + trans_cam_to_world
                            temp_npy_path = npy_path.replace(
                                ".npz", f"_completion_mc_{sample_index}.npz"
                            )
                            np.savez(
                                temp_npy_path,
                                pc_full=aligned_cloud,
                                pc_full_world=aligned_world,
                                std_out2=mc_std_out2,
                            )
                            temp_input_files.append(temp_npy_path)
                            mc_graspnet_start = time.perf_counter()
                            cgnet_inference(
                                GLOBAL_CONFIG,
                                CKPT_DIR,
                                input_paths=temp_npy_path,
                                local_regions=True,
                                filter_grasps=True
                            )
                            mc_graspnet_time += time.perf_counter() - mc_graspnet_start
                            pred_name = os.path.basename(temp_npy_path).replace(".npz", "")
                            pred_path = os.path.join("results", f"predictions_{pred_name}.npz")
                            if not os.path.isfile(pred_path):
                                raise FileNotFoundError(f"Contact-GraspNet did not write expected prediction {pred_path}")
                            pred_data = np.load(pred_path, allow_pickle=True)
                            combined = {key: pred_data[key] for key in pred_data.files}
                            pred_data.close()
                            combined["std_out2"] = mc_std_out2
                            np.savez(pred_path, **combined)
                            mc_prediction_paths.append(pred_path)

                    finally:
                        # Clean up temporary input files
                        for f in temp_input_files:
                            if os.path.exists(f):
                                os.remove(f)

                    if not mc_prediction_paths:
                        self.get_logger().warn("❌ No MC prediction files found, skipping this strawberry.")
                        self.get_logger().info(
                            f"[Timing] Dropout MC completion: {mc_completion_time:.3f}s, "
                            f"MC GraspNet: {mc_graspnet_time:.3f}s"
                        )
                        self.get_logger().info(
                            f"[Timing] Mode dropout (aborted): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (no MC predictions)")
                        continue

                    # --- MC diagnostics: sigma stats + front-axis pass rates ---
                    sigma_bins = []
                    front_pass = []
                    front_neg = []
                    for pred_path in mc_prediction_paths:
                        try:
                            pred = np.load(pred_path, allow_pickle=True)
                        except Exception as exc:
                            self.get_logger().warn(f"[Dropout] Failed to load {pred_path}: {exc}")
                            continue
                        # === Uncertainty stats ===
                        if "std_out2" in pred:
                            s = np.asarray(pred["std_out2"])
                            if s.ndim == 2 and s.shape[0] == 3 and s.shape[1] != 3:
                                s = s.T
                            sigma = np.sqrt((s ** 2).mean(axis=1))
                            if sigma.size:
                                sigma_bins.append(sigma)
                            mean_sigma = float(sigma.mean())
                        else:
                            sigma = None
                            mean_sigma = 0.0

                        # === Filtered grasp stats (aligns with dropout filtering) ===
                        grasps_dict = pred.get("pred_grasps_cam", None)
                        scores_dict = pred.get("scores", None)
                        if grasps_dict is not None and scores_dict is not None:
                            grasps = grasps_dict.item().get(-1, [])
                            scores = scores_dict.item().get(-1, np.array([]))
                            if len(grasps):
                                approach = np.stack([g[:3, 2] / (np.linalg.norm(g[:3, 2]) + 1e-8) for g in grasps])
                                dots = approach @ front_axis
                                front_pass.append(float((dots > front_dot_thresh).mean()))
                                front_neg.append(float((dots < -front_dot_thresh).mean()))

                    if sigma_bins:
                        sigma_all = np.concatenate(sigma_bins)
                        self.get_logger().info(
                            "[Dropout] MC sigma stats: "
                            f"min={sigma_all.min():.4f}m, median={np.median(sigma_all):.4f}m, "
                            f"mean={sigma_all.mean():.4f}m, max={sigma_all.max():.4f}m"
                        )
                    if front_pass:
                        self.get_logger().info(
                            "[Dropout] MC front-axis rates: "
                            f"avg pass> {front_dot_thresh:.2f} = {np.mean(front_pass):.2f}, "
                            f"avg neg< -{front_dot_thresh:.2f} = {np.mean(front_neg):.2f}"
                        )

                    self.get_logger().info(f"Found {len(mc_prediction_paths)} files for LCB calculation.")
                    lcb_start = time.perf_counter()
                    metric = lcb_for_one_fruit(
                        mc_prediction_paths,
                        front_axis=front_axis,
                        local_std_thresh=LOCAL_UNCERTAINTY_THRESHOLD,
                        global_std_thresh=GLOBAL_UNCERTAINTY_THRESHOLD,
                        lcb_confidence=confidence_z,
                        use_optimization=DROPOUT_USE_OPTIMIZATION
                    )
                    lcb_time = time.perf_counter() - lcb_start
                    self.get_logger().info(
                        f"[Timing] Dropout LCB ({'optimized' if metric.get('optimization_used') else 'original'}): "
                        f"{lcb_time:.3f}s"
                    )
                    self.get_logger().info(
                        f"[Dropout] μ={metric['mean_eps']:.3e}, σ={metric['std_eps']:.3e}, "
                        f"LCB={metric['LCB_fruit']:.3e}, decision={metric['decision']} "
                        f"(z={metric['confidence_z']:.2f})"
                    )
                    self.get_logger().info(
                        f"[Timing] Dropout MC completion: {mc_completion_time:.3f}s, "
                        f"MC GraspNet: {mc_graspnet_time:.3f}s"
                    )

                    if metric["decision"] == "ABSTAIN":
                        self.get_logger().info("🚫 High uncertainty → skipping this strawberry")
                        self.get_logger().info(
                            f"[Timing] Mode dropout (abstained): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (LCB abstain)")
                        continue

                    # LCB passed: uncertainty is acceptable
                    # Use the BASELINE completion for final grasp (not MC samples)
                    self.get_logger().info(
                        f"[Dropout] LCB passed → Using baseline prediction file: {baseline_pred_path}"
                    )
                    
                    # Verify baseline prediction file exists
                    if not os.path.exists(baseline_pred_path):
                        self.get_logger().warn(f"[Dropout] Baseline prediction file not found: {baseline_pred_path}")
                        self.get_logger().info(
                            f"[Timing] Mode dropout (missing baseline pred): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (missing baseline prediction)")
                        continue

                    # Select the executable grasp from the aligned MC-mean shape,
                    # not from the unrelated single stochastic completion used
                    # for the initial diagnostic prediction.
                    mean_world_cloud = (mc_mean_cloud @ rot_cam_to_world.T) + trans_cam_to_world
                    mean_input_path = npy_path.replace(".npz", "_mc_mean.npz")
                    np.savez(
                        mean_input_path,
                        pc_full=mc_mean_cloud,
                        pc_full_world=mean_world_cloud,
                        std_out2=mc_std_out2,
                    )
                    cgnet_inference(
                        GLOBAL_CONFIG,
                        CKPT_DIR,
                        input_paths=mean_input_path,
                        local_regions=True,
                        filter_grasps=True,
                    )
                    mean_pred_path = os.path.join(
                        "results",
                        f"predictions_{os.path.basename(mean_input_path).replace('.npz', '')}.npz",
                    )
                    if not os.path.isfile(mean_pred_path):
                        raise FileNotFoundError(f"Contact-GraspNet did not write expected prediction {mean_pred_path}")
                    mean_pred_data = np.load(mean_pred_path, allow_pickle=True)
                    mean_pred_fields = {key: mean_pred_data[key] for key in mean_pred_data.files}
                    mean_pred_data.close()
                    mean_pred_fields["std_out2"] = mc_std_out2
                    np.savez(mean_pred_path, **mean_pred_fields)
                    os.remove(mean_input_path)
                    baseline_pred_path = mean_pred_path


# TRY FRONT AXIS FILTERING
                    pred_data = np.load(baseline_pred_path, allow_pickle=True)
                    grasps_dict = pred_data.get("pred_grasps_cam", None)
                    if grasps_dict is not None:
                        grasps_cam = grasps_dict.item().get(-1, [])
                        # if len(grasps_cam) > 0:
                        #     self._publish_grasp_candidates(
                        #         grasps_cam, 
                        #         self.transform, 
                        #         detections_msg.header.stamp,
                        #         front_axis=front_axis,
                        #         front_dot_thresh=front_dot_thresh,
                        #         frame="camera"
                        #     )


                    detection, final_pose = self._build_grasp_detection(
                        baseline_pred_path,
                        self.transform,
                        detections_msg.header.stamp,
                        target_center=target_center,
                        override_grasps=None,
                    )
                    if detection:
                        detections_msg.detections.append(detection)
                        final_poses.append(final_pose)
                        self.get_logger().info("🍓 Reliable fruit → detection appended (dropout)")
                    
                    # Clean up MC prediction files (but preserve baseline files)
                    # Baseline files preserved: npy_path and baseline_pred_path
                    for p in mc_prediction_paths:
                        if os.path.exists(p):
                            os.remove(p)
                    self.get_logger().info(f"[Dropout] Baseline files preserved: {npy_path}, {baseline_pred_path}")
                    self.get_logger().info(
                        f"[Timing] Mode dropout: {time.perf_counter() - mode_start:.3f}s"
                    )

                # -------- VILLE BASELINE MODE ---------------------------------------------
                elif GRASP_SELECTION_MODE.lower() == "ville":
                    mode_start = time.perf_counter()
                    self.get_logger().info("🏗️ Running Ville-style uncertainty baseline")

                    K = 10
                    completed_world_clouds = []

                    for _ in range(K):
                        completed_cam = completion_forward(
                            self.completion_model,
                            partial_cam_ds,
                            stochastic=True,
                        )
                        cc_cam = np.asarray(completed_cam, dtype=np.float32)
                        if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                            cc_cam = cc_cam.T
                        cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
                        completed_world_clouds.append(cc_world)

                    min_len = min(pc.shape[0] for pc in completed_world_clouds)
                    mean_shape = np.mean(
                        np.stack([pc[:min_len] for pc in completed_world_clouds], axis=0),
                        axis=0
                    )

                    mean_npy_path = npy_path.replace(".npz", "_ville_mean.npz")
                    np.savez(mean_npy_path, pc_full_world=mean_shape)

                    cgnet_inference(
                        GLOBAL_CONFIG,
                        CKPT_DIR,
                        input_paths=mean_npy_path,
                        local_regions=True,
                        filter_grasps=True,
                    )

                    pred_name = os.path.basename(mean_npy_path).replace(".npz", "")
                    pred_path = f"results/predictions_{pred_name}.npz"

                    pred_data = np.load(pred_path, allow_pickle=True)
                    grasps = pred_data["pred_grasps_cam"].item()[-1]
                    scores = pred_data["scores"].item()[-1]

                    from .algo_nodropout import select_best_grasp_nodropout
                    res = select_best_grasp_nodropout(pred_path, front_axis=front_axis)

                    if not res["ok"]:
                        continue

                    valid_indices = res["valid_indices"]

                    mean_scores = np.full(len(grasps), -np.inf, dtype=np.float32)
                    for i in valid_indices:
                        mean_scores[i] = scores[i]

                    best_idx = int(np.argmax(mean_scores))

                    detection, final_pose = self._build_grasp_detection(
                        pred_path,
                        self.transform,
                        detections_msg.header.stamp,
                        target_center=target_center,
                        override_grasps={
                            "pred_grasps_cam": {-1: [grasps[best_idx]]},
                            "scores": {-1: np.array([scores[best_idx]])},
                        },
                        filter_vertical=True,
                    )

                    if detection:
                        detections_msg.detections.append(detection)
                        final_poses.append(final_pose)

                    self.get_logger().info(
                        f"[Timing] Ville baseline: {time.perf_counter() - mode_start:.3f}s"
                    )

# -------- NO-DROP-OUT MODE ---------------------------------------------
                elif GRASP_SELECTION_MODE.lower() == "no_dropout":
                    mode_start = time.perf_counter()
                    # Get the prediction file from the initial grasp inference
                    expected_pred = os.path.basename(npy_path).replace(".npz", "")
                    matching = sorted(glob.glob(f"results/*{expected_pred}*.npz"))
                    if not matching:
                        self.get_logger().warn(f"❌ No prediction file for {expected_pred}")
                        self.get_logger().info(
                            f"[Timing] Mode no_dropout (no pred file): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (no prediction file)")
                        continue
                    latest_pred = matching[-1]
                    
                    # Inject std_out2 if available
                    src_data = np.load(npy_path, allow_pickle=True)
                    if "std_out2" in src_data:
                        dst_data = np.load(latest_pred, allow_pickle=True)
                        combined = {k: dst_data[k] for k in dst_data.files}
                        combined["std_out2"] = src_data["std_out2"]
                        np.savez(latest_pred, **combined)


# TRY FRONT AXIS FILTERING
                    pred_data = np.load(latest_pred, allow_pickle=True)
                    grasps_dict = pred_data.get("pred_grasps_cam", None)
                    if grasps_dict is not None:
                        grasps_cam = grasps_dict.item().get(-1, [])
                        # if len(grasps_cam) > 0:
                        #     self._publish_grasp_candidates(
                        #         grasps_cam, 
                        #         self.transform, 
                        #         detections_msg.header.stamp,
                        #         front_axis=front_axis,
                        #         front_dot_thresh=front_dot_thresh,
                        #         frame="camera"
                        #     )


                    from .algo_nodropout import select_best_grasp_nodropout
                    res = select_best_grasp_nodropout(latest_pred, front_axis=front_axis)
                    if not res["ok"]:
                        self.get_logger().warn("⚠️ No valid grasps after filtering → skipping strawberry")
                        self.get_logger().info(
                            f"[Timing] Mode no_dropout (no valid grasps): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (no valid grasps)")
                        continue

                    # Build detection using same chosen npz
                    detection, final_pose = self._build_grasp_detection(
                        latest_pred,
                        self.transform,
                        detections_msg.header.stamp,
                        target_center=target_center,
                    )
                    if detection:
                        detections_msg.detections.append(detection)
                        final_poses.append(final_pose)
                        self.get_logger().info(
                            f"[No-Dropout] top score={res['best_score']:.3f}, "
                            f"survivors={res['n_survivors']}"
                        )
                    self.get_logger().info(
                        f"[Timing] Mode no_dropout: {time.perf_counter() - mode_start:.3f}s"
                    )

                # -------- BASELINE MODE -------------------------------------------------
                elif GRASP_SELECTION_MODE.lower() == "baseline":
                    mode_start = time.perf_counter()
                    # Get the prediction file from the initial grasp inference
                    expected_pred = os.path.basename(npy_path).replace(".npz", "")
                    matching = sorted(glob.glob(f"results/*{expected_pred}*.npz"))
                    if not matching:
                        self.get_logger().warn(f"❌ No prediction file for {expected_pred}")
                        self.get_logger().info(
                            f"[Timing] Mode baseline (no pred file): {time.perf_counter() - mode_start:.3f}s"
                        )
                        log_strawberry_timing("skipped (no prediction file)")
                        continue
                    latest_pred = matching[-1]
                    
                    # Inject std_out2 if available
                    src_data = np.load(npy_path, allow_pickle=True)
                    if "std_out2" in src_data:
                        dst_data = np.load(latest_pred, allow_pickle=True)
                        combined = {k: dst_data[k] for k in dst_data.files}
                        combined["std_out2"] = src_data["std_out2"]
                        np.savez(latest_pred, **combined)
                    
# # TRY FRONT AXIS FILTERING
                    pred_data = np.load(latest_pred, allow_pickle=True)
                    grasps_dict = pred_data.get("pred_grasps_cam", None)
                    if grasps_dict is not None:
                        grasps_cam = grasps_dict.item().get(-1, [])
                        # if len(grasps_cam) > 0:
                        #     self._publish_grasp_candidates(
                        #         grasps_cam, 
                        #         self.transform, 
                        #         detections_msg.header.stamp,
                        #         front_axis=front_axis,
                        #         front_dot_thresh=front_dot_thresh,
                        #         frame="camera"
                        #     )
                    

                    self.get_logger().info("[Baseline] Using original GraspNet top-1 grasp (no filtering)")
                    detection, final_pose = self._build_grasp_detection(
                        latest_pred,
                        self.transform,
                        detections_msg.header.stamp,
                        target_center=target_center,
                        filter_vertical=False,
                    )
                    if detection:
                        detections_msg.detections.append(detection)
                        final_poses.append(final_pose)
                    self.get_logger().info(
                        f"[Timing] Mode baseline: {time.perf_counter() - mode_start:.3f}s"
                    )

                # -------- ERROR HANDLING ------------------------------------------------
                else:
                    self.get_logger().error(f"❌ Unknown GRASP_SELECTION_MODE: {GRASP_SELECTION_MODE}")
                    log_strawberry_timing("skipped (unknown grasp selection mode)")
                    continue
                # ============================================================
                log_strawberry_timing("completed")



            if not detections_msg.detections:
                return self._empty_detection_msg()

            # Publish all collected visualization markers
            self._publish_completion_poses(completion_centroids, detections_msg.header.stamp)
            # self._publish_final_grasp_poses(final_poses, detections_msg.header.stamp)

            self.publisher_.publish(detections_msg)
            # self.get_logger().info(
            #     f"✅ Published {len(detections_msg.detections)} grasp poses for current frame"
            # )
            return detections_msg

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.get_logger().error(f"Error processing image: {e}")
            return self._empty_detection_msg()

    # ----------------------------------------------------------------------
    def _build_grasp_detection(self, pred_npz_path: str, transform: TransformStamped, stamp, target_center=None,
                               override_grasps=None, filter_vertical: bool = True):
        if override_grasps is not None:
            data = None
            grasps_dict = override_grasps["pred_grasps_cam"]
            scores_dict = override_grasps["scores"]
        else:
            data = np.load(pred_npz_path, allow_pickle=True)
            grasps_dict = data["pred_grasps_cam"].item()
            scores_dict = data["scores"].item()

        if -1 not in grasps_dict or len(grasps_dict[-1]) == 0:
            self.get_logger().warn("❌ No grasps found in GraspNet output")
            return None, None

        rot = R.from_quat([
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        ]).as_matrix()
        trans = np.array([
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z,
        ])

        grasps = grasps_dict[-1]
        scores = scores_dict[-1]


        # Optionally filter out vertical grasps (jaws above each other) before selection
        if filter_vertical:
            from .grasp_utils import is_grasp_vertical
            non_vertical_indices = []
            vertical_thresh = 0.5  # Same threshold as in filtering functions (60° from vertical)
            
            for i, g in enumerate(grasps):
                # Transform grasp to world frame for vertical check
                T_cam_to_world = np.eye(4, dtype=np.float32)
                T_cam_to_world[:3, :3] = rot
                T_cam_to_world[:3, 3] = trans
                g_world = T_cam_to_world @ g
                
                if not is_grasp_vertical(g_world, vertical_thresh):
                    non_vertical_indices.append(i)
            
            if not non_vertical_indices:
                self.get_logger().warn("❌ All grasps are vertically oriented (jaws above each other)")
                return None, None
            
            # Keep only non-vertical grasps
            grasps = [grasps[i] for i in non_vertical_indices]
            scores = scores[non_vertical_indices]
            self.get_logger().info(f"Filtered out {len(grasps_dict[-1]) - len(grasps)} vertical grasps, {len(grasps)} remaining (threshold={vertical_thresh:.1f})")
        else:
            self.get_logger().info("ℹ️ Skipping vertical-grasp filtering (baseline/no-filter mode)")


        grasp_centers_cam = np.array([g[:3, 3] for g in grasps])

        grasp_centers_world = (grasp_centers_cam @ rot.T) + trans
        # rot maps camera -> world, apply directly (no transpose)
        # grasp_centers_world = (rot @ grasp_centers_cam.T).T + trans

        best_idx = int(np.argmax(scores))
        if target_center is not None and grasp_centers_world.size > 0:
            distances = np.linalg.norm(grasp_centers_world - target_center, axis=1)
            close_indices = np.where(distances < 0.05)[0]
            if close_indices.size > 0:
                sub_scores = scores[close_indices]
                best_idx = int(close_indices[np.argmax(sub_scores)])
            else:
                best_idx = int(np.argmin(distances))
            self.get_logger().info(
                f"Selected grasp idx {best_idx} with world-distance {distances[best_idx]:.4f} m "
                f"and score {scores[best_idx]:.3f}"
            )
        best_grasp = grasps[best_idx]
        best_center_world = grasp_centers_world[best_idx]

        T_cam_to_world = np.eye(4, dtype=np.float32)
        T_cam_to_world[:3, :3] = rot
        T_cam_to_world[:3, 3] = trans
        best_world = T_cam_to_world @ best_grasp
        if target_center is not None:
            approach_axis = best_world[:3, 2]
            approach_axis_norm = approach_axis / (np.linalg.norm(approach_axis) + 1e-8)
            delta_to_center = target_center - best_center_world
            forward_component = np.dot(delta_to_center, approach_axis_norm)
            best_world = best_world.copy()
            best_world[:3, 3] += approach_axis_norm * forward_component
            best_center_world = best_world[:3, 3]
            residual = best_center_world - target_center
            self.get_logger().info(
                f"Adjusted grasp forward by {forward_component:.4f} m along approach axis."
            )
            self.get_logger().info(
                f"Post-adjust diff (m): dx={residual[0]:.4f}, dy={residual[1]:.4f}, dz={residual[2]:.4f}"
            )

        # self._publish_grasp_axes(best_world[:3, 3], best_world[:3, :3], stamp)

        detection = Detection3D()
        detection.header.stamp = stamp
        detection.header.frame_id = WORLD_FRAME



        # # Fallback to GraspNet pose if no target_center provided
        # detection.bbox.center.position.x = float(best_world[0, 3])
        # detection.bbox.center.position.y = float(best_world[1, 3])
        # detection.bbox.center.position.z = float(best_world[2, 3])
        # print(f"⚠️  Using GraspNet pose (no strawberry center available)")


        # Override position with strawberry center (target_center) instead of GraspNet pose
        if target_center is not None:
            detection.bbox.center.position.x = float(target_center[0])
            detection.bbox.center.position.y = float(target_center[1])
            detection.bbox.center.position.z = float(target_center[2])
            # print(f"✅ OVERRIDE: Using strawberry center position instead of GraspNet pose")
            print(f"   GraspNet pose was: [{best_world[0, 3]:.6f}, {best_world[1, 3]:.6f}, {best_world[2, 3]:.6f}]")
            # print(f"   Strawberry center: [{target_center[0]:.6f}, {target_center[1]:.6f}, {target_center[2]:.6f}]")
        else:
            # Fallback to GraspNet pose if no target_center provided
            detection.bbox.center.position.x = float(best_world[0, 3])
            detection.bbox.center.position.y = float(best_world[1, 3])
            detection.bbox.center.position.z = float(best_world[2, 3])
            print(f"⚠️  Using GraspNet pose (no strawberry center available)")




        quat = R.from_matrix(best_world[:3, :3]).as_quat()
        detection.bbox.center.orientation.x = float(quat[0])
        detection.bbox.center.orientation.y = float(quat[1])
        detection.bbox.center.orientation.z = float(quat[2])
        detection.bbox.center.orientation.w = float(quat[3])
        detection.bbox.size.x = detection.bbox.size.y = detection.bbox.size.z = 0.05

        return detection, best_world

    def publish_top_grasp(self, pred_npz_path: str, transform: TransformStamped, stamp, target_center=None):
        detection, final_pose = self._build_grasp_detection(
            pred_npz_path,
            transform,
            stamp,
            target_center=target_center
        )
        if detection is None:
            return None

        msg = Detection3DArray()
        msg.header.stamp = stamp
        msg.header.frame_id = WORLD_FRAME
        detection.header = msg.header
        msg.detections.append(detection)
        self.publisher_.publish(msg)
        self.get_logger().info("✅ Published top-1 GraspNet pose")
        return msg

    # ----------------------------------------------------------------------
    def get_strawberry_locations(self, rgb_image):
        yolo_start = time.perf_counter()
        results = self.yolo_model.track(source=rgb_image, persist=True, conf=0.6, verbose=False)
        yolo_time = time.perf_counter() - yolo_start
        if results[0].boxes.id is None:
            self.get_logger().info(f"[Timing] YOLO inference: {yolo_time:.3f}s (no detections)")
            self.get_logger().warn("strawberry not detected")
            return None, None, None, None

        masks_list = []
        bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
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
            f"[Timing] YOLO inference: {yolo_time:.3f}s, "
            f"SAM inference: {sam_time:.3f}s ({len(bboxes)} boxes)"
        )

        centers, sizes = [], []
        segmented_world, segmented_cam = [], []

        z_size = 0.03
        Hc, Wc, _ = self.cloud_xyz.shape

        for mask in masks_list:
            if mask is None:
                continue
            if mask.shape[:2] != (Hc, Wc):
                mask = cv2.resize(mask.astype(np.uint8), (Wc, Hc), interpolation=cv2.INTER_NEAREST)

            z = self.cloud_xyz[:, :, 2]
            valid = (mask > 0) & np.isfinite(z) & (z < 2.0)
            uvs = np.argwhere(valid)
            if uvs.size == 0:
                continue
            rows, cols = uvs[:, 0], uvs[:, 1]
            pts = self.cloud_xyz[rows, cols, :]
            if pts.shape[0] < 10:
                continue
            pts_cam = None
            if self.cloud_cam_xyz is not None:
                pts_cam = self.cloud_cam_xyz[rows, cols, :]
            x_size = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            y_size = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            sizes.append(np.array([x_size, y_size, z_size], dtype=np.float32))
            xyz = np.median(pts, axis=0)
            # xyz[2] += self.centroid_depth_offset
            self.get_logger().info(f"object detected at: {xyz}")
            centers.append(xyz.astype(np.float32))
            segmented_world.append(pts.copy())
            if pts_cam is not None:
                segmented_cam.append(pts_cam.copy())
            else:
                segmented_cam.append(None)

        if len(centers) == 0:
            return None, None, None, None
        return centers, sizes, segmented_world, segmented_cam

    # ----------------------------------------------------------------------
    def image_callback(self, msg):
        self.rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.last_rgb_header = msg.header
        self.height = msg.height
        self.width = msg.width

        try:
            target_frame = msg.header.frame_id #sim topic (shoulder_eye_camera)
            # target_frame = "camera_link" #real topic
            # Log the original frame in which the image was published
            # self.get_logger().info(f"image_callback: incoming image header.frame_id='{target_frame}'")
            # [INFO] [1764842816.034775131] [strawberry_detector]: image_callback: incoming image header.frame_id='camera_color_optical_frame'
            self.transform = self.tf_buffer.lookup_transform(WORLD_FRAME, target_frame, rclpy.time.Time())
        except Exception:
            self.get_logger().info(f"Could not transform detection from '{target_frame}' to 'world'")


    # ----------------------------------------------------------------------
    def pointcloud_callback(self, msg: PointCloud2):
        """Convert pointcloud into (H,W,3) numpy array in world frame (organized cloud)."""
        # self.get_logger().info(
        #     f"[DEBUG] PointCloud2 info: height={msg.height}, width={msg.width}, "
        #     f"point_step={msg.point_step}, row_step={msg.row_step}, "
        #     f"fields={[f.name for f in msg.fields]}"
        # )

        try:
            h, w = int(msg.height), int(msg.width)
            target_h, target_w = self.height, self.width
            if target_h is None or target_w is None:
                self.get_logger().warn("RGB image dimensions unknown; skipping point cloud frame.")
                return

            if h <= 1 or w <= 1:
                log_msg = (
                    f"⚠️ Received unorganized cloud (height={h}, width={w}) — reshaping to stored RGB dimensions "
                    f"({target_h}, {target_w})."
                )
                if not self.warned_unorganized_cloud:
                    self.get_logger().warn(log_msg)
                    self.warned_unorganized_cloud = True
                else:
                    self.get_logger().debug(log_msg)
            else:
                self.warned_unorganized_cloud = False



            target_frame = msg.header.frame_id #sim topic (shoulder_eye_camera)
            # target_frame = "camera_link" #real topic
            # Log the original frame in which the pointcloud was published
            # self.get_logger().info(f"pointcloud_callback: incoming pointcloud header.frame_id='{target_frame}'")
            # [INFO] [1764842816.134421887] [strawberry_detector]: pointcloud_callback: incoming pointcloud header.frame_id='camera_depth_optical_frame'
            if not self.tf_buffer.can_transform(WORLD_FRAME, target_frame, rclpy.time.Time()):
                self.get_logger().warn(f"TF not yet available for world<-{target_frame}, skipping frame")
                return

            transform = self.tf_buffer.lookup_transform(WORLD_FRAME, target_frame, rclpy.time.Time())


            # --- Convert PointCloud2 to numpy/array dict ---
            cloud_arr = rnp.numpify(msg)

            num_expected = int(target_h * target_w)

            def _flatten_xyz(arr_like) -> np.ndarray:
                flat = np.asarray(arr_like, dtype=np.float32).reshape(-1, 3)
                return flat

            pts_flat = None
            if isinstance(cloud_arr, dict):
                # ros2_numpy may return dicts depending on build; support common keys
                if 'xyz' in cloud_arr:
                    pts_flat = _flatten_xyz(cloud_arr['xyz'])
                elif all(k in cloud_arr for k in ('x', 'y', 'z')):
                    pts_flat = np.stack(
                        (np.asarray(cloud_arr['x'], dtype=np.float32),
                         np.asarray(cloud_arr['y'], dtype=np.float32),
                         np.asarray(cloud_arr['z'], dtype=np.float32)),
                        axis=-1
                    ).reshape(-1, 3)
                elif 'points' in cloud_arr:
                    pts_flat = _flatten_xyz(cloud_arr['points'])
                else:
                    raise TypeError(f"Unsupported point cloud dict keys: {list(cloud_arr.keys())}")
            else:
                dtype_names = getattr(cloud_arr, 'dtype', None)
                if dtype_names is None or getattr(dtype_names, 'names', None) is None:
                    raise TypeError(f"Unexpected point cloud type: {type(cloud_arr)}")
                names = dtype_names.names
                if 'xyz' in names:
                    pts_flat = cloud_arr['xyz'].view(np.float32).reshape(-1, 3)
                elif all(f in names for f in ['x', 'y', 'z']):
                    pts_flat = np.stack(
                        (np.asarray(cloud_arr['x'], dtype=np.float32),
                         np.asarray(cloud_arr['y'], dtype=np.float32),
                         np.asarray(cloud_arr['z'], dtype=np.float32)),
                        axis=-1
                    )
                else:
                    raise ValueError(f"Unexpected point fields: {names}")

            if pts_flat.shape[0] != num_expected:
                self.get_logger().warn(
                    f"Point cloud count {pts_flat.shape[0]} does not match image grid ({target_h}x{target_w}={num_expected}); skipping."
                )
                return

            pts = pts_flat.reshape(target_h, target_w, 3)
            self.cloud_cam_xyz = pts.copy()

            # --- Transform to world coordinates ---
            rot = Transform.Rotation.from_quat([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w
            ]).as_matrix()
            trans = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z
            ], dtype=np.float32)


            pts_world = (pts.reshape(-1, 3) @ rot.T) + trans                                      
            # rot maps camera -> world; apply directly (no transpose)
            # pts_world = (rot @ pts.reshape(-1, 3).T).T + trans
            pts_world = pts_world.reshape(target_h, target_w, 3)

            self.cloud_xyz = pts_world
            self.last_cloud_time = self.get_clock().now()  # Track data freshness
            self._publish_cloud(pts_world.reshape(-1, 3), "/input_cloud_world", frame_id=WORLD_FRAME, publisher=self.full_cloud_pub)
            self.transform = transform  # cache valid transform
            # self.get_logger().info(f"✅ Organized cloud received: {self.cloud_xyz.shape}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.get_logger().warn(f"Failed to parse organized pointcloud: {e}")

    # ----------------------------------------------------------------------
    def depth_callback(self, msg):
        try:
            self.depth = self.bridge.imgmsg_to_cv2(msg)
        except Exception:
            self.depth = None


# ----------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = RGBDSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt, shutting down.')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
