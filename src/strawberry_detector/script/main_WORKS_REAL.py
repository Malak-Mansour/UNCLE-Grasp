'''
occ: % of removed points
    0.1: 6.9+-4.6
    0.2: 28.8+-12.2
    0.3: 63.1+-15.9
    0.4: 87.4+-13.9




0 occ: 
    mean: 0.004 
    max: 0.0643 

0.1 occ: 
    mean: 0.0038 
    max: 0.0958 

0.2 occ: 
    mean: 0.0036 
    max: 0.0474 

0.3 occ: 
    mean: 0.0031 
    max: 0.0322 

0.4 occ: 
    mean: 0.0036 
    max: 0.0303
'''

# USING CAMERA INTRINSICS AND CHANGED DEPTH TOPICS FOR POINT CLOUD 
# main_works_0_occ.py

import numpy as np
import torch
import sys, os, glob
import random
import rclpy
from rclpy.node import Node
import rclpy.time
from sensor_msgs.msg import Image, PointCloud2, CameraInfo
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


# === Completion model checkpoint selection ===
root = "Uncertainty_aware_grasping_ros/PointAttN_Modified_uncertainty/log/"


# === Grasp selection algorithm ===
# GRASP_SELECTION_MODE = "baseline"
# GRASP_SELECTION_MODE = "no_dropout"
# MODEL_NAME = "PointAttN_baseline_cd_matching_f1"
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn_sim/best_cd_t_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_cd_debug_pcn_all_occ/best_cd_p_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_no_occ_cd_debug_pcn/best_cd_t_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_occ_0.1_cd_debug_pcn/best_cd_p_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_occ_0.2_cd_debug_pcn/best_cd_p_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_occ_0.3_cd_debug_pcn/best_cd_p_coarse_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_occ_0.4_cd_debug_pcn/best_cd_p_coarse_network.pth")



# === Occlusion parameters ===
leaf_coverage = 0.3 # 0.0, 0.1, 0.2, 0.3, 0.4 number of points to be removed to simulate occlusion
leaf_thickness = 0.5 # in meters



GRASP_SELECTION_MODE = "dropout"
MODEL_NAME = "PointAttN_baseline_cd_matching_f1_MC"
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_cd_debug_pcn_all_occ/best_f1_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_no_occ_cd_debug_pcn/best_f1_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_occ_0.1_cd_debug_pcn/best_f1_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_occ_0.2_cd_debug_pcn/best_f1_network.pth")
COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_occ_0.3_cd_debug_pcn/best_f1_network.pth")
# COMPLETION_CKPT = os.path.join(root, "PointAttN_baseline_cd_matching_f1_MC_occ_0.4_cd_debug_pcn/best_cd_p_coarse_network.pth")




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
        # self.centroid_depth_offset = 0.05  # shift centroid deeper along world Z
# TRY FRONT AXIS FILTERING
        self.grasp_candidates_pub = self.create_publisher(MarkerArray, "/grasp_candidates", 10)
        self.grasp_candidate_length = 0.08
        
        # === Pose visualization publishers ===
        self.yolo_poses_pub = self.create_publisher(MarkerArray, "/yolo_sam_poses", 10)
        self.completion_poses_pub = self.create_publisher(MarkerArray, "/completion_poses", 10)
        self.final_poses_pub = self.create_publisher(MarkerArray, "/final_grasp_poses", 10) 

        # === Subscriptions ===
        # sim topics
        # self.rgb_sub = self.create_subscription(Image, '/shoulder_eye/rgb', self.image_callback, 1)  
        # self.depth_sub = self.create_subscription(Image, '/shoulder_eye/depth', self.depth_callback, 1)  
        # self.pc_sub = self.create_subscription(PointCloud2, '/shoulder_eye/pointcloud', self.pointcloud_callback, 1)  
        
        # real topics
        # self.rgb_sub = self.create_subscription(Image, '/camera/camera/color/image_rect_raw', self.image_callback, 1)  #D405
        self.rgb_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 1)  #D435
        self.depth_sub = self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, 1) 
        self.pc_sub = self.create_subscription(PointCloud2, '/camera/camera/depth/color/points', self.pointcloud_callback, 1)
        self.camera_info_sub = self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.camera_info_callback, 1)  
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
        self.camera_info = None
        self.k_matrix = None
        self.k_inv = None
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

        package_share_directory = get_package_share_directory('strawberry_detector')
        model_path = os.path.join(package_share_directory, 'yolo_model.pt')
        self.yolo_model = YOLO(model_path)
        checkpoint = os.path.join(package_share_directory, "sam2_hiera_small.pt")
        model_cfg = "sam2_hiera_s.yaml"
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

        # === Display window setup ===
        cv2.namedWindow("YOLO Detection Results", cv2.WINDOW_AUTOSIZE)

        # === TF listener ===
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # === Completion model ===
        config_path = "Uncertainty_aware_grasping_ros/PointAttN_Modified_uncertainty/cfgs/PointAttN.yaml"
        ckpt_path   = COMPLETION_CKPT
        model_name  = MODEL_NAME        
        self.completion_model = CompletionModel(config_path, ckpt_path, model_name)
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


# TRY FRONT AXIS FILTERING
    def _publish_grasp_candidates(self, grasps, transform: TransformStamped, stamp, 
                                   front_axis=None, front_dot_thresh=0.7, frame="camera"):
        """
        Publish arrows showing approach direction of all candidate grasps.
        
        Args:
            grasps: list of 4x4 grasp matrices (in camera frame)
            transform: camera->world transform
            stamp: ROS timestamp
            front_axis: direction vector for filtering (in camera frame), e.g. [0,0,1]
            front_dot_thresh: dot product threshold for frontal grasps
            frame: "camera" or "world" - which frame the grasps are in
        
        Color coding:
            - Green: passes front-axis filter (frontal approach)
            - Red: fails front-axis filter (side/back approach)
            - Yellow: no filter applied
        """
        if grasps is None or len(grasps) == 0:
            return
        
        # Transform to world if needed
        if frame == "camera":
            rot = R.from_quat([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ]).as_matrix()
# TRY TRANSFORMATION
            # rot = R.from_quat([
            #     transform.transform.rotation.w,
            #     transform.transform.rotation.x,
            #     transform.transform.rotation.y,
            #     transform.transform.rotation.z,
            # ]).as_matrix()

            
            trans = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ])
            T_cam_to_world = np.eye(4, dtype=np.float32)
            T_cam_to_world[:3, :3] = rot
            T_cam_to_world[:3, 3] = trans
            
            grasps_world = [T_cam_to_world @ g for g in grasps]
            grasps_cam = grasps
        else:
            grasps_world = grasps
            grasps_cam = None
        
        # Check front-axis filter if provided
        if front_axis is not None and grasps_cam is not None:
            front_axis = np.array(front_axis)
            front_axis = front_axis / (np.linalg.norm(front_axis) + 1e-8)
            approach_vecs = np.array([g[:3, 2] / (np.linalg.norm(g[:3, 2]) + 1e-8) for g in grasps_cam])
            dots = approach_vecs @ front_axis
            passes_filter = dots > front_dot_thresh
        else:
            passes_filter = [None] * len(grasps_world)
        
        marker_array = MarkerArray()
        for idx, (g_world, passes) in enumerate(zip(grasps_world, passes_filter)):
            position = g_world[:3, 3]
            approach_dir = g_world[:3, 2] / (np.linalg.norm(g_world[:3, 2]) + 1e-8)
            
            # Color based on filter result
            color = ColorRGBA()
            if passes is None:
                color.r, color.g, color.b, color.a = 1.0, 1.0, 0.0, 0.7  # yellow (no filter)
            elif passes:
                color.r, color.g, color.b, color.a = 0.0, 1.0, 0.0, 0.8  # green (pass)
            else:
                color.r, color.g, color.b, color.a = 1.0, 0.0, 0.0, 0.5  # red (fail)
            
            marker = Marker()
            marker.header.frame_id = WORLD_FRAME
            marker.header.stamp = stamp
            marker.ns = "grasp_candidates"
            marker.id = idx
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            marker.scale.x = 0.005  # shaft diameter
            marker.scale.y = 0.01   # head diameter
            marker.scale.z = 0.015  # head length
            marker.color = color
            
            origin = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
            end_vec = position + approach_dir * self.grasp_candidate_length
            marker.points = [
                origin,
                Point(x=float(end_vec[0]), y=float(end_vec[1]), z=float(end_vec[2]))
            ]
            marker_array.markers.append(marker)
        
        self.grasp_candidates_pub.publish(marker_array)
        self.get_logger().info(
            f"Published {len(grasps_world)} grasp candidate arrows "
            f"(green={sum(passes_filter)}, red={sum(not p for p in passes_filter if p is not None)})"
        )

    def _publish_yolo_sam_poses(self, centers, stamp):
        """Publish spheres at YOLO/SAM detected strawberry positions."""
        if not centers:
            return
        
        marker_array = MarkerArray()
        for i, center in enumerate(centers):
            marker = Marker()
            marker.header.frame_id = WORLD_FRAME
            marker.header.stamp = stamp
            marker.ns = "yolo_sam_poses"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            
            # Position
            marker.pose.position.x = float(center[0])
            marker.pose.position.y = float(center[1])
            marker.pose.position.z = float(center[2])
            marker.pose.orientation.w = 1.0
            
            # Scale
            marker.scale.x = marker.scale.y = marker.scale.z = 0.03
            
            # Color (blue for YOLO/SAM detections)
            marker.color.r = 0.0
            marker.color.g = 0.5
            marker.color.b = 1.0
            marker.color.a = 0.8
            
            marker_array.markers.append(marker)
        
        self.yolo_poses_pub.publish(marker_array)
        self.get_logger().info(f"📍 Published {len(centers)} YOLO/SAM pose markers (blue spheres)")

    def _display_yolo_results(self, rgb_image, yolo_results):
        """Display RGB image with YOLO detection results overlay."""
        if rgb_image is None:
            return
        
        # Create a copy of the image to draw on
        display_image = rgb_image.copy()
        
        if yolo_results and len(yolo_results) > 0 and yolo_results[0].boxes is not None:
            boxes = yolo_results[0].boxes
            if boxes.xyxy is not None:
                bboxes = boxes.xyxy.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy() if boxes.conf is not None else None
                
                # Draw bounding boxes and confidence scores
                for i, box in enumerate(bboxes):
                    x1, y1, x2, y2 = box
                    
                    # Draw rectangle
                    cv2.rectangle(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw confidence score if available
                    if confidences is not None and i < len(confidences):
                        conf_text = f"Strawberry: {confidences[i]:.2f}"
                        cv2.putText(display_image, conf_text, (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.putText(display_image, "Strawberry", (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Display the image
        cv2.imshow("YOLO Detection Results", display_image)
        cv2.waitKey(1)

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
        
        self.completion_poses_pub.publish(marker_array)
        self.get_logger().info(f"🔶 Published {len(completed_centroids)} completion pose markers (orange spheres)")

    def _publish_final_grasp_poses(self, final_poses, stamp):
        """Publish coordinate frames at final grasp poses."""
        if not final_poses:
            return
        
        marker_array = MarkerArray()
        for i, pose in enumerate(final_poses):
            # Extract position and rotation
            position = pose[:3, 3]
            rotation = pose[:3, :3]
            
            # Create coordinate frame (X=red, Y=green, Z=blue axes)
            colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
            basis = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
            
            for axis_idx, (axis_vec, color_vals) in enumerate(zip(basis, colors)):
                marker = Marker()
                marker.header.frame_id = WORLD_FRAME
                marker.header.stamp = stamp
                marker.ns = "final_grasp_poses"
                marker.id = i * 3 + axis_idx  # Unique ID for each axis
                marker.type = Marker.ARROW
                marker.action = Marker.ADD
                
                # Scale
                marker.scale.x = 0.015  # shaft diameter
                marker.scale.y = 0.025  # head diameter
                marker.scale.z = 0.02   # head length
                
                # Color
                marker.color.r = color_vals[0]
                marker.color.g = color_vals[1]
                marker.color.b = color_vals[2]
                marker.color.a = 1.0
                
                # Arrow points
                origin = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
                end_vec = position + rotation @ axis_vec * 0.06  # 6cm axes
                marker.points = [
                    origin,
                    Point(x=float(end_vec[0]), y=float(end_vec[1]), z=float(end_vec[2]))
                ]
                marker_array.markers.append(marker)
        
        self.final_poses_pub.publish(marker_array)
        self.get_logger().info(f"🎯 Published {len(final_poses)} final grasp pose coordinate frames")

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
# TRY TRANSFORMATION
            # # Use scalar_first=True to match working version (W, X, Y, Z order)
            # rot_cam_to_world = Transform.Rotation.from_quat([
            #     transform.transform.rotation.w,
            #     transform.transform.rotation.x,
            #     transform.transform.rotation.y,
            #     transform.transform.rotation.z,
            # ], scalar_first=True).as_matrix()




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
            # Try depth method first (like demo), fallback to point cloud method
            centers, sizes, segmented_world, segmented_cam = self.get_strawberry_locations_depth_method(rgb_image)
            if centers is None:
                self.get_logger().info("Depth method failed, trying point cloud method...")
                centers, sizes, segmented_world, segmented_cam = self.get_strawberry_locations(rgb_image)
            if centers is None or len(centers) == 0 or segmented_world is None:
                return self._empty_detection_msg()

            # Visualize YOLO/SAM detected poses
            stamp = (
                self.last_rgb_header.stamp if self.last_rgb_header else self.get_clock().now().to_msg()
            )
            self._publish_yolo_sam_poses(centers, stamp)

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
                target_center = centers_arr[idx]
                self.get_logger().info(f"▶ Processing strawberry {rank}/{len(ordered_indices)} at {target_center}")

                partial_world = np.asarray(segmented_world[idx], dtype=np.float32)
                partial_world = self._clean_cloud(partial_world)
                if partial_world.size == 0:
                    self.get_logger().warn("Segmented point cloud is empty after cleaning; skipping completion.")
                    continue

                
                # --- Apply artificial occlusion ---
                partial_world_before = len(partial_world)
                partial_world = create_leaf_occlusion(partial_world, leaf_coverage=leaf_coverage, leaf_thickness=leaf_thickness)
                self.get_logger().info(f"🌿 Applied leaf occlusion: {partial_world_before} → {len(partial_world)} points (coverage={leaf_coverage:.2f})")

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









                pts_cam = segmented_cam[idx]
                if pts_cam is None:
                    pts_cam = (partial_world - trans_cam_to_world) @ rot_cam_to_world
# TRY TRANSFORMATION
                    # pts_cam = ((partial_world - trans_cam_to_world) @ rot_cam_to_world.T)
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
                self._publish_cloud(
                    partial_cam,
                    "/partial_cloud_cam",
                    # frame_id="shoulder_eye_camera", # sim topic
                    frame_id="camera_link", # real topic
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

                torch.cuda.empty_cache()
                self.get_logger().info("Running PointAttN completion model...")
                completed_cam, std_out2 = self.completion_model.complete(partial_cam_ds)

                cc_cam = np.asarray(completed_cam)
                if cc_cam.ndim == 2 and cc_cam.shape[0] == 3 and cc_cam.shape[1] != 3:
                    cc_cam = cc_cam.T
                cc_cam = self._clean_cloud(cc_cam)


                cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
# TRY TRANSFORMATION
                # cc_world = (rot_cam_to_world @ cc_cam.T).T + trans_cam_to_world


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
                    # frame_id="shoulder_eye_camera", # sim topic
                    frame_id="camera_link", # real topic
                    publisher=self.completed_cam_pub
                )

                # Collect completion centroid and update target center
                completion_centroid = cc_world.mean(axis=0)
                completion_centroids.append(completion_centroid)
                
                # Update target_center to use completed strawberry center instead of partial
                target_center = completion_centroid
                self.get_logger().info(f"🎯 Updated target center from partial {centers_arr[idx]} to completed {target_center}")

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

                torch.cuda.empty_cache()
                cgnet_inference(
                    GLOBAL_CONFIG,
                    CKPT_DIR,
                    input_paths=npy_path,
                    local_regions=True,
                    filter_grasps=True
                )

                # ============================================================
                # 🔹 Grasp Selection Switch: baseline / no_dropout / dropout
                # ============================================================
                front_axis = np.array([0, 0, 1])  # adjust for your camera frame
                front_dot_thresh = 0.7

                # -------- DROP-OUT MODE -------------------------------------------------
                if GRASP_SELECTION_MODE.lower() == "dropout":
                    from .algo_dropout import (
                        lcb_for_one_fruit,
                        filter_grasps_dropout,
                    )
                    
                    # 🔍 DEBUG: Print which LCB function is being imported
                    # print(f"🔍 DEBUG: Imported lcb_for_one_fruit from: {lcb_for_one_fruit.__module__}")
                    # print(f"🔍 DEBUG: Function docstring: {lcb_for_one_fruit.__doc__[:100] if lcb_for_one_fruit.__doc__ else 'No docstring'}...")
                    
                    # NOTE: The baseline completion is already saved above at npy_path
                    # This creates: /tmp/strawberry_{rank}.npz -> results/predictions_strawberry_{rank}.npz
                    # The baseline prediction file is preserved for comparison/analysis
                    baseline_pred_name = os.path.basename(npy_path).replace('.npz', '')
                    baseline_pred_path = f"results/predictions_{baseline_pred_name}.npz"
                    self.get_logger().info(f"[Dropout] Baseline completion saved to: {npy_path}")
                    self.get_logger().info(f"[Dropout] Baseline prediction file: {baseline_pred_path}")
                    
                    num_completion_samples = 20
                    # self.get_logger().info(f"Running completion model for {num_completion_samples} MC samples...")
                    confidence_z = dropout_confidence_from_occlusion(leaf_coverage)

                    mc_prediction_paths = []
                    temp_input_files = []

                    try:
                        for i in range(num_completion_samples):
                            # self.get_logger().info(f"  - MC Completion Sample {i+1}/{num_completion_samples}")
                            torch.cuda.empty_cache()
                            
                            # 1. Run completion model
                            completed_cam, std_out2 = self.completion_model.complete(partial_cam_ds)
                            cc_cam = self._clean_cloud(np.asarray(completed_cam))
                            cc_world = (cc_cam @ rot_cam_to_world.T) + trans_cam_to_world
# TRY TRANSFORMATION
                            # cc_world = (rot_cam_to_world @ cc_cam.T).T + trans_cam_to_world

                            # 2. Save a unique input file for this completion result
                            temp_npy_path = npy_path.replace('.npz', f'_completion_mc_{i}.npz')
                            s = np.asarray(std_out2)
                            if s.ndim == 2 and s.shape[0] == 3 and s.shape[1] != 3:
                                s = s.T
                            np.savez(temp_npy_path, pc_full=cc_cam, pc_full_world=cc_world, std_out2=s)
                            temp_input_files.append(temp_npy_path)

                            # 3. Run grasp inference ONCE for this specific completed cloud
                            cgnet_inference(
                                GLOBAL_CONFIG,
                                CKPT_DIR,
                                input_paths=temp_npy_path,
                                local_regions=True,
                                filter_grasps=True
                            )

                        # 4. Collect all the generated prediction files
                        base_pred_name = os.path.basename(npy_path).replace('.npz', '')
                        mc_prediction_paths = sorted(glob.glob(f"results/predictions_{base_pred_name}_completion_mc_*.npz"))

                        # Inject std_out2 into each prediction file
                        for pred_path in mc_prediction_paths:
                            try:
                                pred_data = np.load(pred_path, allow_pickle=True)
                                # The input file (temp_npy_path) already has the correct std_out2
                                input_data = np.load(pred_path.replace("results/predictions_", "/tmp/").replace(".npz", ".npz"), allow_pickle=True)
                                if "std_out2" in input_data:
                                    combined = {k: pred_data[k] for k in pred_data.files}
                                    combined["std_out2"] = input_data["std_out2"]
                                    np.savez(pred_path, **combined)
                            except Exception as e:
                                self.get_logger().warn(f"Could not inject std_out2 into {pred_path}: {e}")

                    finally:
                        # Clean up temporary input files
                        for f in temp_input_files:
                            if os.path.exists(f):
                                os.remove(f)

                    if not mc_prediction_paths:
                        self.get_logger().warn("❌ No MC prediction files found, skipping this strawberry.")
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
                    
                    # 🔍 DEBUG: Print which LCB method is being called
                    # print(f"🚀 DEBUG: About to call lcb_for_one_fruit with {len(mc_prediction_paths)} files")
                    # print(f"🚀 DEBUG: Function type: {type(lcb_for_one_fruit)}")
                    # print(f"🚀 DEBUG: Files to process: {mc_prediction_paths[:3]}..." if len(mc_prediction_paths) > 3 else f"🚀 DEBUG: Files: {mc_prediction_paths}")
                    
                    import time
                    start_time = time.perf_counter()
                    # print(f"🔄 DEBUG: Calling lcb_for_one_fruit NOW...")
                    
                    try:
                        metric = lcb_for_one_fruit(
                            mc_prediction_paths,
                            front_axis=front_axis,
                            lcb_confidence=confidence_z
                        )
                        
                        elapsed_time = time.perf_counter() - start_time
                        print(f"⏱️ DEBUG: LCB calculation completed in {elapsed_time:.2f} seconds")
                        if elapsed_time > 10:
                            print(f"⚠️ DEBUG: SLOW! Expected < 1s for optimized version")
                        elif elapsed_time < 1:
                            print(f"🎉 DEBUG: FAST! Optimization is working")
                        else:
                            print(f"📊 DEBUG: Moderate speed ({elapsed_time:.1f}s)")
                            
                    except Exception as e:
                        elapsed_time = time.perf_counter() - start_time
                        print(f"❌ DEBUG: LCB calculation failed after {elapsed_time:.2f}s")
                        print(f"❌ DEBUG: Error: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        raise
                    self.get_logger().info(
                        f"[Dropout] μ={metric['mean_eps']:.3e}, σ={metric['std_eps']:.3e}, "
                        f"LCB={metric['LCB_fruit']:.3e}, decision={metric['decision']} "
                        f"(z={metric['confidence_z']:.2f})"
                    )
                    
                    # Print rejection statistics
                    if 'rejection_summary' in metric and metric['rejection_summary']:
                        total_rejections = {}
                        total_grasps_processed = 0
                        for rej_dict in metric['rejection_summary']:
                            for reason, count in rej_dict.items():
                                total_rejections[reason] = total_rejections.get(reason, 0) + count
                                if reason != 'global_sigma':  # global_sigma is per-fruit, others are per-grasp
                                    total_grasps_processed += count
                        
                        self.get_logger().info("📊 GRASP REJECTION SUMMARY:")
                        if total_rejections.get('global_sigma', 0) > 0:
                            self.get_logger().info(f"   🔴 Global uncertainty: {total_rejections['global_sigma']} fruits rejected")
                        if total_rejections.get('vertical_grasp', 0) > 0:
                            self.get_logger().info(f"   🔴 Vertical orientation: {total_rejections['vertical_grasp']} grasps rejected")
                        if total_rejections.get('front_angle', 0) > 0:
                            self.get_logger().info(f"   🔴 Front approach: {total_rejections['front_angle']} grasps rejected")
                        if total_rejections.get('local_sigma', 0) > 0:
                            self.get_logger().info(f"   🔴 Local uncertainty: {total_rejections['local_sigma']} grasps rejected")
                        if total_rejections.get('jaw_intersection', 0) > 0:
                            self.get_logger().info(f"   🔴 Jaw intersection: {total_rejections['jaw_intersection']} grasps rejected")
                        
                        total_survivors = sum(metric.get('survivors_per_sample', [0]))
                        self.get_logger().info(f"   ✅ Total grasps accepted: {total_survivors}")
                        self.get_logger().info(f"   📈 Acceptance rate: {total_survivors}/{total_survivors + sum(total_rejections.values())} = {total_survivors/(total_survivors + sum(total_rejections.values()))*100:.1f}%" if (total_survivors + sum(total_rejections.values())) > 0 else "   📈 No grasps to process")

                    if metric["decision"] == "ABSTAIN":
                        self.get_logger().info("🚫 High uncertainty → skipping this strawberry")
                        continue

                    # LCB passed: uncertainty is acceptable
                    # Use the BASELINE completion for final grasp (not MC samples)
                    self.get_logger().info(
                        f"[Dropout] LCB passed → Using baseline prediction file: {baseline_pred_path}"
                    )
                    
                    # Verify baseline prediction file exists
                    if not os.path.exists(baseline_pred_path):
                        self.get_logger().warn(f"[Dropout] Baseline prediction file not found: {baseline_pred_path}")
                        continue


# TRY FRONT AXIS FILTERING
                    pred_data = np.load(baseline_pred_path, allow_pickle=True)
                    grasps_dict = pred_data.get("pred_grasps_cam", None)
                    if grasps_dict is not None:
                        grasps_cam = grasps_dict.item().get(-1, [])
                        if len(grasps_cam) > 0:
                            self._publish_grasp_candidates(
                                grasps_cam, 
                                self.transform, 
                                detections_msg.header.stamp,
                                front_axis=front_axis,
                                front_dot_thresh=front_dot_thresh,
                                frame="camera"
                            )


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
# -------- NO-DROP-OUT MODE ---------------------------------------------
                elif GRASP_SELECTION_MODE.lower() == "no_dropout":
                    # Get the prediction file from the initial grasp inference
                    expected_pred = os.path.basename(npy_path).replace(".npz", "")
                    matching = sorted(glob.glob(f"results/*{expected_pred}*.npz"))
                    if not matching:
                        self.get_logger().warn(f"❌ No prediction file for {expected_pred}")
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
                        if len(grasps_cam) > 0:
                            self._publish_grasp_candidates(
                                grasps_cam, 
                                self.transform, 
                                detections_msg.header.stamp,
                                front_axis=front_axis,
                                front_dot_thresh=front_dot_thresh,
                                frame="camera"
                            )


                    from .algo_nodropout import select_best_grasp_nodropout
                    res = select_best_grasp_nodropout(latest_pred, front_axis=front_axis)
                    if not res["ok"]:
                        self.get_logger().warn("⚠️ No valid grasps after filtering → skipping strawberry")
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

                # -------- BASELINE MODE -------------------------------------------------
                elif GRASP_SELECTION_MODE.lower() == "baseline":
                    # Get the prediction file from the initial grasp inference
                    expected_pred = os.path.basename(npy_path).replace(".npz", "")
                    matching = sorted(glob.glob(f"results/*{expected_pred}*.npz"))
                    if not matching:
                        self.get_logger().warn(f"❌ No prediction file for {expected_pred}")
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
                        if len(grasps_cam) > 0:
                            self._publish_grasp_candidates(
                                grasps_cam, 
                                self.transform, 
                                detections_msg.header.stamp,
                                front_axis=front_axis,
                                front_dot_thresh=front_dot_thresh,
                                frame="camera"
                            )


                    self.get_logger().info("[Baseline] Using original GraspNet top-1 grasp (no filtering)")
                    detection, final_pose = self._build_grasp_detection(
                        latest_pred,
                        self.transform,
                        detections_msg.header.stamp,
                        target_center=target_center,
                    )
                    if detection:
                        detections_msg.detections.append(detection)
                        final_poses.append(final_pose)

                # -------- ERROR HANDLING ------------------------------------------------
                else:
                    self.get_logger().error(f"❌ Unknown GRASP_SELECTION_MODE: {GRASP_SELECTION_MODE}")
                    continue
                # ============================================================



            if not detections_msg.detections:
                return self._empty_detection_msg()

            # Publish all collected visualization markers
            self._publish_completion_poses(completion_centroids, detections_msg.header.stamp)
            self._publish_final_grasp_poses(final_poses, detections_msg.header.stamp)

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
                               override_grasps=None):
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

        # Filter out vertical grasps (jaws above each other) before selection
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
            return None
        
        # Keep only non-vertical grasps
        grasps = [grasps[i] for i in non_vertical_indices]
        scores = scores[non_vertical_indices]
        self.get_logger().info(f"Filtered out {len(grasps_dict[-1]) - len(grasps)} vertical grasps, {len(grasps)} remaining (threshold={vertical_thresh:.1f})")


        grasp_centers_cam = np.array([g[:3, 3] for g in grasps])

        grasp_centers_world = (grasp_centers_cam @ rot.T) + trans
        # rot maps camera -> world, apply directly (no transpose)
        # grasp_centers_world = (rot @ grasp_centers_cam.T).T + trans


# TRY TRANSFORMATION
        # # Use scalar_first=True to match working version (W, X, Y, Z order)
        # rot = R.from_quat([
        #     transform.transform.rotation.w,
        #     transform.transform.rotation.x,
        #     transform.transform.rotation.y,
        #     transform.transform.rotation.z,
        # ], scalar_first=True).as_matrix()
        # trans = np.array([
        #     transform.transform.translation.x,
        #     transform.transform.translation.y,
        #     transform.transform.translation.z,
        # ])

        # grasps = grasps_dict[-1]
        # scores = scores_dict[-1]

        # grasp_centers_cam = np.array([g[:3, 3] for g in grasps])

        # # Use direct transformation (no transpose) to match working version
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

        self._publish_grasp_axes(best_world[:3, 3], best_world[:3, :3], stamp)

        detection = Detection3D()
        detection.header.stamp = stamp
        detection.header.frame_id = WORLD_FRAME
        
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
        
# DEBUGGING CAMERA
        # Print final grasp position being sent to controller (equivalent to demo's "Object Position")
        # print("===================================================")
        # print(f"CONTROLLER TARGET (world frame): [{detection.bbox.center.position.x:.6f}, {detection.bbox.center.position.y:.6f}, {detection.bbox.center.position.z:.6f}]")
        # print("===================================================")


        # HARDCODED GRASP POSE FOR DEBUGGING
        # detection.bbox.center.position.x = 0.556758
        # detection.bbox.center.position.y = 0.026621
        # detection.bbox.center.position.z = 0.543905
        
        # Keep the original orientation calculation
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
    def get_strawberry_locations_depth_method(self, rgb_image):
        """Get strawberry locations using depth image method (like demo)"""
        if self.depth is None or self.k_inv is None:
            self.get_logger().warn("Missing depth image or camera intrinsics for depth method")
            return None, None, None, None

        results = self.yolo_model.track(source=rgb_image, persist=True, conf=0.6, verbose=False)
        
        # Display YOLO detection results
        self._display_yolo_results(rgb_image, results)
        
# DEBUGGING CAMERA
        # print("===== YOLO Bounding Boxes (Depth Method) =====")
        # if results[0].boxes.xyxy is not None:
        #     bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        #     for i, box in enumerate(bboxes):
        #         print(f"Box {i}: x1={box[0]}, y1={box[1]}, x2={box[2]}, y2={box[3]} (center: {(box[0]+box[2])//2}, {(box[1]+box[3])//2})")
        # print("===============================================")
        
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

# DEBUGGING CAMERA 
        # print(f"Number of masks: {len(masks_list)}")
        # for i, mask in enumerate(masks_list):
        #     print(f"Mask {i} shape: {mask.shape}, non-zero pixels: {np.sum(mask > 0)}")

        centers, sizes = [], []
        segmented_world, segmented_cam = [], []
        z_size = 0.03

        for mask in masks_list:
            if mask is None:
                continue
            
            # Resize mask if needed
            if mask.shape[:2] != self.depth.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (self.depth.shape[1], self.depth.shape[0]), interpolation=cv2.INTER_NEAREST)

            # Apply depth filtering like demo
            depth_condition = (self.depth > 200) & (self.depth < 1000)
            valid = (mask > 0) & depth_condition
            uvs = np.argwhere(valid)
            
            if uvs.size == 0:
                continue
            
            vus = uvs[:, [1, 0]]  # switch to (u,v) format
            u, v = uvs[:, 0], uvs[:, 1]
            depths = self.depth[u, v] / 1000.0  # convert to meters

# DEBUGGING CAMERA 
            # print(f"Depth values stats: min={np.min(depths):.3f}, max={np.max(depths):.3f}, median={np.median(depths):.3f}")

            # Project to 3D using camera intrinsics (like demo)
            pixels = np.column_stack([vus, np.ones(vus.shape[0])]).astype(np.float32)
            k_inv_p = self.k_inv @ pixels.T
            pixel_points = k_inv_p * depths
# DEBUGGING CAMERA 
            # print(f"Pixel points shape: {pixel_points.shape}")
            # print(f"Pixel points stats: X={np.median(pixel_points[0,:]):.3f}, Y={np.median(pixel_points[1,:]):.3f}, Z={np.median(pixel_points[2,:]):.3f}")

            # Apply trimming like demo
            x_ordered = np.sort(pixel_points[0, :])
            y_ordered = np.sort(pixel_points[1, :])
            n_points = pixel_points.shape[1]
            start_idx = n_points // 10
            end_idx = start_idx + int(n_points * 0.80)
            trimmed_x = x_ordered[start_idx:end_idx]
            trimmed_y = y_ordered[start_idx:end_idx]

            x_size = np.max(trimmed_x) - np.min(trimmed_x)
            y_size = np.max(trimmed_y) - np.min(trimmed_y)
            sizes.append(np.array([x_size, y_size, z_size]))
            
            xyz_cam = np.median(pixel_points, axis=1)
            # print(f"Camera frame object detected at: {xyz_cam}")
            
            # Convert to world coordinates using transform
            if self.transform is not None:
                rot = Transform.Rotation.from_quat([
                    self.transform.transform.rotation.x,
                    self.transform.transform.rotation.y,
                    self.transform.transform.rotation.z,
                    self.transform.transform.rotation.w,
                ]).as_matrix()
                trans = np.array([
                    self.transform.transform.translation.x,
                    self.transform.transform.translation.y,
                    self.transform.transform.translation.z,
                ], dtype=np.float32)
                
                # Transform center to world frame
                xyz_world = (xyz_cam @ rot.T) + trans
                centers.append(xyz_world.astype(np.float32))
                
                # Transform point cloud to world
                pts_world = (pixel_points.T @ rot.T) + trans
                pts_cam = pixel_points.T
                
                segmented_world.append(pts_world.copy())
                segmented_cam.append(pts_cam.copy())
            else:
                # No transform available, use camera frame coordinates
                centers.append(xyz_cam.astype(np.float32))
                segmented_world.append(pixel_points.T.copy())
                segmented_cam.append(pixel_points.T.copy())

        if len(centers) == 0:
            return None, None, None, None
        return centers, sizes, segmented_world, segmented_cam

    def get_strawberry_locations(self, rgb_image):
        # # ========== 🔧 DEBUG: Hardcoded positions for testing ========== 
        # self.get_logger().info("🔧 DEBUG MODE: Using hardcoded strawberry positions")
        # hardcoded_centers = [
        #     np.array([0.467102, 0.054246, 0.576428], dtype=np.float32),
        #     np.array([0.463544, 0.141844, 0.562499], dtype=np.float32),
        #     np.array([0.483707, -0.070492, 0.576306], dtype=np.float32),
        #     np.array([0.461430, 0.220704, 0.590701], dtype=np.float32)
        # ]
        # '''
        # Object Position: [0.467102, 0.054246, 0.576428]
        # Object Position: [0.463544, 0.141844, 0.562499]
        # Object Position: [0.483707, -0.070492, 0.576306]
        # Object Position: [0.461430, 0.220704, 0.590701]
        # '''

        # hardcoded_sizes = [
        #     np.array([0.05, 0.05, 0.03], dtype=np.float32) for _ in hardcoded_centers
        # ]
        
        # for i, center in enumerate(hardcoded_centers):
        #     self.get_logger().info(f"🍓 Strawberry {i+1} hardcoded at: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
        
        # # Publish visualization of hardcoded positions
        # self._publish_yolo_sam_poses(hardcoded_centers, self.get_clock().now().to_msg())
        
        # # For segmented_world/cam, we'll create dummy point clouds at those positions
        # segmented_world = []
        # segmented_cam = []
        # for center in hardcoded_centers:
        #     # Create a small point cloud around each center (for visualization purposes)
        #     dummy_pts = center.reshape(1, 3) + np.random.randn(100, 3) * 0.01
        #     segmented_world.append(dummy_pts.astype(np.float32))
        #     segmented_cam.append(None)  # We don't have camera frame for hardcoded positions
        
        # return hardcoded_centers, hardcoded_sizes, segmented_world, segmented_cam
        

        results = self.yolo_model.track(source=rgb_image, persist=True, conf=0.6, verbose=False)
        
        # Display YOLO detection results
        self._display_yolo_results(rgb_image, results)
        
# DEBUGGING CAMERA
        # print("===== YOLO Bounding Boxes =====")
        # if results[0].boxes.xyxy is not None:
        #     bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        #     for i, box in enumerate(bboxes):
        #         print(f"Box {i}: x1={box[0]}, y1={box[1]}, x2={box[2]}, y2={box[3]} (center: {(box[0]+box[2])//2}, {(box[1]+box[3])//2})")
        # print("===============================")
        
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
# DEBUGGING CAMERA 
            # print(f"Point cloud shape: {pts.shape}")
            # print(f"Point cloud stats: X={np.median(pts[:,0]):.3f}, Y={np.median(pts[:,1]):.3f}, Z={np.median(pts[:,2]):.3f}")


            if pts.shape[0] < 10:
                continue
            pts_cam = None
            if self.cloud_cam_xyz is not None:
                pts_cam = self.cloud_cam_xyz[rows, cols, :]
# DEBUGGING CAMERA 
                # print(f"Camera frame point cloud shape: {pts_cam.shape}")
                # print(f"Camera frame point cloud stats: X={np.median(pts_cam[:,0]):.3f}, Y={np.median(pts_cam[:,1]):.3f}, Z={np.median(pts_cam[:,2]):.3f}")
                # xyz_cam = np.median(pts_cam, axis=0)
                # print(f"Camera frame object detected at: {xyz_cam}")
                
                # # Transform to world frame for immediate printing
                # if hasattr(self, 'transform') and self.transform is not None:
                #     rotation = Transform.Rotation.from_quat([
                #         self.transform.transform.rotation.w,
                #         self.transform.transform.rotation.x,
                #         self.transform.transform.rotation.y,
                #         self.transform.transform.rotation.z
                #         ],
                #         scalar_first=True
                #     ).as_matrix()
                #     translation = np.array([
                #         self.transform.transform.translation.x,
                #         self.transform.transform.translation.y,
                #         self.transform.transform.translation.z
                #         ])
                #     xyz_cam_world = rotation @ xyz_cam + translation
                #     print(f"Camera frame object in world coordinates: {xyz_cam_world}")
                # else:
                #     print("Camera frame object in world coordinates: No transform available")
            x_size = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            y_size = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            sizes.append(np.array([x_size, y_size, z_size], dtype=np.float32))
            xyz = np.median(pts, axis=0)
            # xyz[2] += self.centroid_depth_offset
            self.get_logger().info(f"object detected at (world frame): {xyz}")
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
            # target_frame = msg.header.frame_id #sim topic (shoulder_eye_camera)
            target_frame = "camera_link" #real topic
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



            # target_frame = msg.header.frame_id #sim topic (shoulder_eye_camera)
            target_frame = "camera_link" #real topic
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
# TRY TRANSFORMATION
            # rot = Transform.Rotation.from_quat([
            #     transform.transform.rotation.w,
            #     transform.transform.rotation.x,
            #     transform.transform.rotation.y,
            #     transform.transform.rotation.z
            # ], scalar_first=True).as_matrix()



            trans = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z
            ], dtype=np.float32)


            pts_world = (pts.reshape(-1, 3) @ rot.T) + trans       
# TRY TRANSFORMATION
            # pts_world = (rot @ pts.reshape(-1, 3).T).T + trans
                               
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

    def camera_info_callback(self, msg):
        """Process camera intrinsics for depth-based 3D projection"""
        self.camera_info = msg
        self.k_matrix = np.array(msg.k, dtype=np.float32).reshape(3, 3)
        self.k_inv = np.linalg.inv(self.k_matrix)

    def __del__(self):
        """Cleanup when node is destroyed"""
        try:
            cv2.destroyAllWindows()
        except:
            pass


# ----------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = RGBDSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt, shutting down.')
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
