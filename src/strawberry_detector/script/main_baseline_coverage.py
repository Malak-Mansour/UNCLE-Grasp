'''
shoulder camera is what is used to detect the strawberries

i want to reduce the gripper angle in arm_control.cpp so it holds strawberries tighter 
    (currently closed angle: 0.2, open angle: 0.7)
coverage was 1.0 and 4 strawberries were detected but the gripper only attempted 1, because loop breaks after 1 execution
'''
import numpy as np
import torch
import sys, os, glob
import random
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
import cv2
import ros2_numpy as rnp
from scipy.spatial.transform import Rotation as R
import open3d as o3d

try:
    from sensor_msgs_py import point_cloud2 as pc2
except Exception:
    import sensor_msgs_py.point_cloud2 as pc2

# === GraspNet + Completion imports ===
from Uncertainty_aware_grasping_ros.contact_graspnet_pytorch.contact_graspnet_pytorch.filter_grasps_ros import (
    cgnet_inference, GLOBAL_CONFIG, CKPT_DIR
)
from Uncertainty_aware_grasping_ros.PointAttN_Modified_uncertainty.test_pcn_MC import CompletionModel

COMPLETION_CKPT = "Uncertainty_aware_grasping_ros/PointAttN_Modified_uncertainty/log/PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn/best_cd_t_coarse_network.pth"
PARTIAL_TOPIC  = "/partial_cloud"
COMPLETED_TOPIC = "/completed_cloud"
WORLD_FRAME = "world"


class RGBDSubscriber(Node):
    def __init__(self):
        super().__init__('strawberry_detector')

        # === Publishers ===
        self.publisher_ = self.create_publisher(Detection3DArray, '/grasp_poses', 10)
        self.partial_pub = self.create_publisher(PointCloud2, PARTIAL_TOPIC, 10)
        self.completed_pub = self.create_publisher(PointCloud2, COMPLETED_TOPIC, 10)
        self.partial_cam_pub = self.create_publisher(PointCloud2, "/partial_cloud_cam", 10)
        self.completed_cam_pub = self.create_publisher(PointCloud2, "/completed_cloud_cam", 10)
        self.full_cloud_pub = self.create_publisher(PointCloud2, "/input_cloud_world", 10)
        self.grasp_marker_pub = self.create_publisher(MarkerArray, "/grasp_axes", 10)
        self.grasp_axis_length = 0.05

        # === Subscriptions ===
        self.rgb_sub = self.create_subscription(Image, '/shoulder_eye/rgb', self.image_callback, 1)
        self.depth_sub = self.create_subscription(Image, '/shoulder_eye/depth', self.depth_callback, 1)
        self.pc_sub = self.create_subscription(PointCloud2, '/shoulder_eye/pointcloud', self.pointcloud_callback, 1)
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
        self.height = None
        self.width = None
        self.warned_unorganized_cloud = False

        # === YOLO + SAM setup ===
        from ultralytics import YOLO
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from ament_index_python.packages import get_package_share_directory

        package_share_directory = get_package_share_directory('strawberry_detector')
        model_path = os.path.join(package_share_directory, 'yolo_model.pt')
        self.yolo_model = YOLO(model_path)
        checkpoint = os.path.join(package_share_directory, "sam2_hiera_small.pt")
        model_cfg = "sam2_hiera_s.yaml"
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

        # === TF listener ===
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # === Completion model ===
        config_path = "Uncertainty_aware_grasping_ros/PointAttN_Modified_uncertainty/cfgs/PointAttN.yaml"
        ckpt_path   = COMPLETION_CKPT
        self.completion_model = CompletionModel(config_path, ckpt_path)
        self.get_logger().info("✅ PointAttN completion model loaded.")

        self.get_logger().info('Detector node has been started.')

        # === Service ===
        self.detection_service = self.create_service(
            ServiceDetection3dArray,
            'strawberry_detection',
            self.handle_detection_request)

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

    def _publish_grasp_axes(self, position: np.ndarray, rotation: np.ndarray, stamp):
        """Publish XYZ axes of grasp pose as markers in world frame."""
        if position is None or rotation is None:
            return
        marker_array = MarkerArray()
        colors = [
            (1.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 1.0),
            (0.0, 0.0, 1.0, 1.0),
        ]
        basis = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
        origin = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
        for idx, (axis_vec, color_vals) in enumerate(zip(basis, colors)):
            color = ColorRGBA()
            color.r, color.g, color.b, color.a = color_vals
            marker = Marker()
            marker.header.frame_id = WORLD_FRAME
            marker.header.stamp = stamp
            marker.ns = "grasp_axes"
            marker.id = idx
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            marker.scale.x = 0.01
            marker.scale.y = 0.02
            marker.scale.z = 0.0
            marker.color = color
            end_vec = position + rotation @ axis_vec * self.grasp_axis_length
            marker.points = [
                origin,
                Point(x=float(end_vec[0]), y=float(end_vec[1]), z=float(end_vec[2]))
            ]
            marker_array.markers.append(marker)
        self.grasp_marker_pub.publish(marker_array)

    def _visualize_cloud(self, pts: np.ndarray, title: str):
        """Local Open3D preview for debugging."""
        if pts.size == 0:
            self.get_logger().warn(f"[Open3D] {title}: empty cloud")
            return
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float32))
            o3d.visualization.draw_geometries([pcd], window_name=title)
        except Exception as exc:
            self.get_logger().warn(f"[Open3D] Failed to visualize {title}: {exc}")

    def _empty_detection_msg(self):
        msg = Detection3DArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = WORLD_FRAME
        return msg

    def handle_detection_request(self, request: ServiceDetection3dArray.Request,
                                 response: ServiceDetection3dArray.Response):
        detection_msg = self.process_image_callback()
        response.detections = detection_msg
        return response

    # ----------------------------------------------------------------------
    def process_image_callback(self):
        if self.rgb is None or self.cloud_xyz is None or self.transform is None:
            print("no image or transform available")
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
            coverage_levels = [i / 10.0 for i in range(1, 11)]  # 0.1 .. 1.0
            coverage = random.choice(coverage_levels)
            coverage = 1.0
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
            best_idx = int(np.argmin(np.linalg.norm(centers_arr, axis=1)))

            # Segmented clouds in world and camera frames
            partial_world = np.asarray(segmented_world[best_idx], dtype=np.float32)
            partial_world = self._clean_cloud(partial_world)
            if partial_world.size == 0:
                self.get_logger().warn("Segmented point cloud is empty after cleaning; skipping completion.")
                return self._empty_detection_msg()
            pts_cam = segmented_cam[best_idx]
            if pts_cam is None:
                pts_cam = (partial_world - trans_cam_to_world) @ rot_cam_to_world
            partial_cam = self._clean_cloud(np.asarray(pts_cam, dtype=np.float32))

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
            self._publish_cloud(partial_cam, "/partial_cloud_cam", frame_id="shoulder_eye_camera", publisher=self.partial_cam_pub)
            # self._visualize_cloud(partial_world, "Segmented Cloud (YOLO/SAM)")

            max_points = 8192
            if partial_cam.shape[0] > max_points:
                idx = np.random.choice(partial_cam.shape[0], max_points, replace=False)
                partial_cam_ds = partial_cam[idx]
            else:
                partial_cam_ds = partial_cam.copy()
            self.get_logger().info(f"Downsampled partial camera-frame cloud to {partial_cam_ds.shape[0]} points for completion")

            torch.cuda.empty_cache()
            self.get_logger().info("Running PointAttN completion model...")
            completed_cam, std_out2 = self.completion_model.complete(partial_cam_ds)

            cc_cam = np.asarray(completed_cam)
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
            self._publish_cloud(cc_cam, "/completed_cloud_cam", frame_id="shoulder_eye_camera", publisher=self.completed_cam_pub)
            # self._visualize_cloud(cc_world, "Completed Cloud (after completion)")

            npy_path = "/tmp/strawberry.npz"
            if std_out2 is None:
                np.savez(npy_path, pc_full=cc_cam, pc_full_world=cc_world)
            else:
                s = np.asarray(std_out2)
                if s.ndim == 2 and s.shape[0] == 3 and s.shape[1] != 3:
                    s = s.T
                np.savez(npy_path, pc_full=cc_cam, pc_full_world=cc_world, std_out2=s)
            self.get_logger().info(f"✅ verifying saved file: {npy_path} → keys: {np.load(npy_path).files}")

            # === GraspNet ===
            torch.cuda.empty_cache()
            cgnet_inference(GLOBAL_CONFIG, CKPT_DIR,
                            input_paths=npy_path,
                            local_regions=True,
                            filter_grasps=True)

            # === Publish top grasp if any ===
            candidates = glob.glob("results/predictions_*.npz")
            if not candidates:
                self.get_logger().warn("❌ No predictions found after GraspNet inference")
                return None
            latest_pred = sorted(candidates)[-1]
            target_center = centers_arr[best_idx]
            detection_msg = self.publish_top_grasp(
                latest_pred,
                self.transform,
                self.last_rgb_header.stamp if self.last_rgb_header else self.get_clock().now().to_msg(),
                target_center=target_center
            )
            if detection_msg is None:
                return self._empty_detection_msg()
            return detection_msg

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.get_logger().error(f"Error processing image: {e}")
            return self._empty_detection_msg()

    # ----------------------------------------------------------------------
    def publish_top_grasp(self, pred_npz_path: str, transform: TransformStamped, stamp, target_center=None):
        msg = Detection3DArray()
        msg.header.stamp = stamp
        msg.header.frame_id = WORLD_FRAME

        data = np.load(pred_npz_path, allow_pickle=True)
        grasps_dict = data["pred_grasps_cam"].item()
        scores_dict = data["scores"].item()

        if -1 not in grasps_dict or len(grasps_dict[-1]) == 0:
            self.get_logger().warn("❌ No grasps found in GraspNet output")
            return None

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

        grasp_centers_cam = np.array([g[:3, 3] for g in grasps])
        grasp_centers_world = (grasp_centers_cam @ rot.T) + trans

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

        self._publish_grasp_axes(best_world[:3, 3], best_world[:3, :3], stamp)

        detection = Detection3D()
        detection.header = msg.header
        detection.bbox.center.position.x = float(best_world[0, 3])
        detection.bbox.center.position.y = float(best_world[1, 3])
        detection.bbox.center.position.z = float(best_world[2, 3])
        quat = R.from_matrix(best_world[:3, :3]).as_quat()
        detection.bbox.center.orientation.x = float(quat[0])
        detection.bbox.center.orientation.y = float(quat[1])
        detection.bbox.center.orientation.z = float(quat[2])
        detection.bbox.center.orientation.w = float(quat[3])
        detection.bbox.size.x = detection.bbox.size.y = detection.bbox.size.z = 0.05

        msg.detections.append(detection)
        self.publisher_.publish(msg)
        self.get_logger().info("✅ Published top-1 GraspNet pose")
        return msg

    # ----------------------------------------------------------------------
    def get_strawberry_locations(self, rgb_image):
        results = self.yolo_model.track(source=rgb_image, persist=True, conf=0.6, verbose=False)
        if results[0].boxes.id is None:
            self.get_logger().warn("strawberry not detected")
            return None, None, None, None

        masks_list = []
        bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.predictor.set_image(rgb_image)
            for box in bboxes:
                input_box = np.array(box).reshape(1, 4)
                masks, _, _ = self.predictor.predict(box=input_box, multimask_output=False)
                mask = (masks > 0).astype(np.uint8) * 255
                masks_list.append(mask[0])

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
            self.transform = self.tf_buffer.lookup_transform(WORLD_FRAME, "shoulder_eye_camera", rclpy.time.Time())
        except Exception:
            self.get_logger().info("Could not transform detection from 'shoulder_eye_camera' to 'world'")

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

            # --- Wait until TF is available ---
            if not self.tf_buffer.can_transform(WORLD_FRAME, "shoulder_eye_camera", rclpy.time.Time()):
                self.get_logger().warn("TF not yet available for world<-shoulder_eye_camera, skipping frame")
                return

            transform = self.tf_buffer.lookup_transform(WORLD_FRAME, "shoulder_eye_camera", rclpy.time.Time())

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
            pts_world = pts_world.reshape(target_h, target_w, 3)

            self.cloud_xyz = pts_world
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
