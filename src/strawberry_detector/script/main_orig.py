import numpy as np
from scipy.stats import trim_mean, tmax, tmin
import torch
import sys, os
from typing import List

import rclpy
from rclpy.node import Node
import rclpy.time
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from cv_bridge import CvBridgea
from vision_msgs.msg import Detection3DArray, Detection3D, BoundingBox3D
# from realsense2_camera_msgs.msg import RGBD
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from geometry_msgs.msg import TransformStamped
from custom_srvs.srv import Detection3dArray as ServiceDetection3dArray
import scipy.spatial.transform as Transform

from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from ament_index_python.packages import get_package_share_directory
import cv2

# NEW: point cloud imports
from sensor_msgs.msg import PointCloud2
try:
    from sensor_msgs_py import point_cloud2 as pc2
except Exception:
    import sensor_msgs_py.point_cloud2 as pc2
import ros2_numpy as rnp
import open3d as o3d

from std_msgs.msg import Header

class RGBDSubscriber(Node):
    def __init__(self):
        super().__init__('strawberry_detector')

        self.publisher_ = self.create_publisher(Detection3DArray, '/grasp_poses', 10)
        
        self.subscription = self.create_subscription(
            Image,
            '/shoulder_eye/rgb',
            self.image_callback,
            1)
        # Depth subscription kept for compatibility but no longer used
        self.depth_subscription = self.create_subscription(
            Image,
            '/shoulder_eye/depth',
            self.depth_callback,
            1)
        # NEW: Subscribe to organized point cloud
        self.pc_subscription = self.create_subscription(
            PointCloud2,
            '/shoulder_eye/pointcloud',  # set pointcloud.ordered_pc:=true in driver
            self.pointcloud_callback,
            1)

        
        self.bridge = CvBridge()
        self.rgb = None
        self.depth = None  # kept but unused
        # self.rgbd_image: Image = None
        self.k = None
        self.transform: TransformStamped = None
        # NEW: store latest organized cloud and RGB header
        self.cloud_xyz = None  # shape (H, W, 3)
        self.last_rgb_header = None
        self.height = None
        self.width = None

        package_share_directory = get_package_share_directory('strawberry_detector')

        # yolo setup
        model_path = os.path.join(package_share_directory, 'yolo_model.pt')
        self.yolo_model = YOLO(model_path)

        # sam2 setup        
        checkpoint =  os.path.join(package_share_directory, "sam2_hiera_small.pt")
        model_cfg = "sam2_hiera_s.yaml"
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))
        self.frame_id = 1

        self.get_logger().info('Detector node has been started.')

        # tf buffer
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # # timer
        # timer: periodically run detection so the node publishes without needing a service call
        self.process_timer = self.create_timer(
            0.2,
            self.process_image_callback
        )

        # service
        self.srv = self.create_service(
            ServiceDetection3dArray, 
            'strawberry_detection', 
            self.detection_callback)

    #     # test
    #     self.test_timer = self.create_timer(
    #         0.05, 
    #         self.test_callback
    #     )
    #     self.count = 0

    # def test_callback(self):
    #     # if self.count > 10:
    #     #     return
    #     self.count += 1
    #     msg = Detection3DArray()    
    #     msg.header.frame_id = "world"
    #     detection = Detection3D()   
    #     detection.bbox.center.position.x = 0.5
    #     detection.bbox.center.position.y = 0.0
    #     detection.bbox.center.position.z = 0.4
    #     detection.bbox.size.x = 0.2
    #     detection.bbox.size.y = 0.2  
    #     detection.bbox.size.z = 0.2
    #     detection.bbox.center.orientation.w = 0.7071068
    #     detection.bbox.center.orientation.x = 0.7071068
    #     detection.bbox.center.orientation.y = 0.0
    #     detection.bbox.center.orientation.z = 0.0
    #     msg.detections.append(detection)       
        
    #     self.publisher_.publish(msg)


    def process_image_callback(self):
        detection_msg = None
        # CHANGED: require RGB, point cloud, and transform
        if self.rgb is None or self.cloud_xyz is None or self.transform is None:
            print("no image or transform available")
            # publish empty msg
            detection_msg = Detection3DArray()    
            detection_msg.header.frame_id = "world"
            # self.publisher_.publish(detection_msg)
            
            # self.rgbd_image = None
            self.transform = None
            return detection_msg
        
        try:
            # Convert ROS Image message to OpenCV image
            rgb_image = self.rgb

            centers, sizes = self.get_strawberry_locations(rgb_image)
            print(f"detected {0 if centers is None else len(centers)} strawberries")
            print(f"centers: {centers}")
            print(f"sizes: {sizes}")

            if centers is not None and len(centers) > 0:
                detection_msg = self.publish_detection(
                    np.array(centers), 
                    np.array(sizes), 
                    self.transform, 
                    # stamp from last RGB header if available
                    (self.last_rgb_header.stamp if self.last_rgb_header else self.get_clock().now().to_msg()))
            else:
                detection_msg = Detection3DArray()    
                detection_msg.header.frame_id = "world"
                self.publisher_.publish(detection_msg)

            self.frame_id += 1
            self.transform = None

            return detection_msg
            
        except Exception as e:
            exc_type, exc_obj, exc_tb = sys.exc_info()
            self.get_logger().error(f'Error processing image: {e}, line {exc_tb.tb_lineno}')

            detection_msg = Detection3DArray()    
            detection_msg.header.frame_id = "world"
            self.publisher_.publish(detection_msg)

            self.transform = None

            return detection_msg


    def publish_detection(self, 
        centers: np.ndarray, 
        sizes: np.ndarray, 
        transform : TransformStamped,
        stamp):

        msg = Detection3DArray()    
        msg.header.stamp = stamp
        msg.header.frame_id = "world"

        # sort the detections
        distance = np.array([np.linalg.norm(c) for c in centers])
        sorted_idx = np.argsort(distance)
        centers = centers[sorted_idx]
        sizes = sizes[sorted_idx]


        # Convert each point to a geometry_msgs/Point message
        for p, s in zip(centers, sizes):
            detection = Detection3D()      
            detection.header = msg.header

            # Convert numpy values to Python float to avoid type errors
            detection.bbox.center.position.x = float(p[0])
            detection.bbox.center.position.y = float(p[1])
            detection.bbox.center.position.z = float(p[2])

            detection.bbox.size.x = float(s[0])
            detection.bbox.size.y = float(s[1])  
            detection.bbox.size.z = float(s[2])

            detection.bbox.center.orientation.w = 0.7071068
            detection.bbox.center.orientation.x = 0.7071068
            detection.bbox.center.orientation.y = 0.0
            detection.bbox.center.orientation.z = 0.0
            print(f"detection: {detection}")

            msg.detections.append(detection)       
        
        self.publisher_.publish(msg)
        self.get_logger().info(f"{len(centers)} strawberries detected")
        return msg


    def get_strawberry_locations(self, rgb_image):
        # Use YOLO to get masks/ids; masks are expected to be 2D arrays aligned with the RGB image
        masks_list, _ = self.image_processing(rgb_image)
        if masks_list is None or self.cloud_xyz is None:
            return None, None

        centers = []
        sizes = []
        z_size = 0.03

        Hc, Wc, _ = self.cloud_xyz.shape
        
        for mask in masks_list:
            if mask is None:
                continue
            # Ensure mask matches cloud dimensions; resize if necessary
            if mask.shape[0] != Hc or mask.shape[1] != Wc:
                mask = cv2.resize(mask.astype(np.uint8), (Wc, Hc), interpolation=cv2.INTER_NEAREST)

            # Valid mask pixels with reasonable depth (Z in meters)
            z = self.cloud_xyz[:, :, 2]
            valid = (mask > 0) & np.isfinite(z) & (z < 2.0)
            uvs = np.argwhere(valid)
            if uvs.size == 0:
                continue

            rows = uvs[:, 0]
            cols = uvs[:, 1]
            pts = self.cloud_xyz[rows, cols, :]  # (N,3)
            # Visualize the 3D points using Open3D
            # pcd = o3d.geometry.PointCloud()
            # pcd.points = o3d.utility.Vector3dVector(pts)
            # o3d.visualization.draw_geometries([pcd])




            # Publish the point cloud as a ROS2 topic in the world frame
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            # header.frame_id = "shoulder_eye_camera" #should be world
            header.frame_id = "world"

            pc_msg = pc2.create_cloud_xyz32(header, pts.tolist())

            # Create a publisher if not already created
            if not hasattr(self, 'pcd_publisher'):
                self.pcd_publisher = self.create_publisher(PointCloud2, '/strawberry_pcd', 10)

            self.pcd_publisher.publish(pc_msg)




            # Sort x and y coordinates for robust size estimate
            x_ordered = np.sort(pts[:, 0])
            y_ordered = np.sort(pts[:, 1])

            n_points = pts.shape[0]
            if n_points < 10:
                continue
            n_keep = int(n_points * 0.80)
            start_idx = n_points // 10  # trim 10% on each side
            end_idx = start_idx + n_keep

            trimmed_x = x_ordered[start_idx:end_idx]
            trimmed_y = y_ordered[start_idx:end_idx]

            x_size = float(np.max(trimmed_x) - np.min(trimmed_x)) if trimmed_x.size else 0.0
            y_size = float(np.max(trimmed_y) - np.min(trimmed_y)) if trimmed_y.size else 0.0

            sizes.append(np.array([x_size, y_size, z_size], dtype=np.float32))

            # Center as robust median of 3D points
            xyz = np.median(pts, axis=0)
            self.get_logger().info(f"object detected at: {xyz}")
            centers.append(xyz.astype(np.float32))

        if len(centers) == 0:
            return None, None
        return centers, sizes
        
       
    def image_processing(self, frame):
        results = self.yolo_model.track(source=frame, persist=True, conf=0.6, verbose=False)
        if results[0].boxes.id is None:
            self.get_logger().warn("strawberry not detected")
            return None, None

        masks_list = []
        bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy().astype(float)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.predictor.set_image(frame)
            # segment only the selected id
            for box in bboxes:
                input_box = np.array(box).reshape(1, 4)            
                masks, _, _ = self.predictor.predict(box=input_box, multimask_output=False)
                # convert the mask to binary (0 and 255)
                mask = (masks > 0).astype(np.uint8) * 255
                masks_list.append(mask[0])

        return masks_list, ids


    def image_callback(self, msg):
         # Convert ROS Image message to OpenCV image
        rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        # store header for stamping
        self.last_rgb_header = msg.header
        self.height = msg.height
        self.width = msg.width

        self.rgb = rgb_image
        
        try:
           self.transform = self.tf_buffer.lookup_transform(
                "world",
                "shoulder_eye_camera",
                rclpy.time.Time())
        except Exception:
            self.get_logger().info(
                f"could not transform detection from 'shoulder_eye_camera' to 'world'")
            return

    # NEW: point cloud callback to cache organized XYZ array
    def pointcloud_callback(self, msg: PointCloud2):
        try:
            if msg.height == 0 or msg.width == 0 or self.height is None or self.width is None:
                return
            
            # this transforms the original scene from the camera frame (shoulder eye) to the world frame
            transform = self.tf_buffer.lookup_transform(
                    "world",
                    "shoulder_eye_camera",
                    # msg.header.frame_id,  # Use the point cloud's frame_id, which is the camera: shoulder eye
                    rclpy.time.Time())
            
      
            cloud_arr = rnp.numpify(msg)  # dtype with fields: x, y, z, etc.

        # Extract XYZ (H, W, 3)
            pts = np.zeros((self.height, self.width, 3), dtype=np.float32)
            # print(cloud_arr.keys())
            pts = cloud_arr["xyz"].view(np.float32).reshape(self.height, self.width, 3)
            self.cloud_xyz = pts
            # rotation = Transform.Rotation.from_quat([
            #     transform.transform.rotation.w,
            #     transform.transform.rotation.x,
            #     transform.transform.rotation.y,
            #     transform.transform.rotation.z
            # ]).as_matrix()
            # translation = np.array([
            #     transform.transform.translation.x,
            #     transform.transform.translation.y,
            #     transform.transform.translation.z
            # ])

            # Correct quaternion order is [x, y, z, w] for SciPy
            rotation = Transform.Rotation.from_quat([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w
            ]).as_matrix()
            translation = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z
            ])

            # Apply transformation
            transformed_pts = np.matmul(pts.reshape(-1, 3), rotation.T) + translation
            transformed_pts = transformed_pts.reshape(self.height, self.width, 3)

            self.cloud_xyz = transformed_pts
            # print(f"Point cloud received with shape: {self.cloud_xyz.shape}")
        except Exception as e:
            self.get_logger().warn(f"Failed to parse pointcloud: {e}")

    def depth_callback(self, msg):
        # Kept for compatibility; depth is no longer used for computation
        try:
            depth_image = self.bridge.imgmsg_to_cv2(msg)
            self.depth = depth_image
        except Exception:
            self.depth = None
    

        
    def detection_callback(self, 
        request: ServiceDetection3dArray.Request, 
        response: ServiceDetection3dArray.Response):
        self.get_logger().warn("received detection request")

        response.detections = self.process_image_callback()
        return response
        

def main(args=None):
    rclpy.init(args=args)
    rgbd_subscriber = RGBDSubscriber()

    try:
        rclpy.spin(rgbd_subscriber)
    except KeyboardInterrupt:
        rgbd_subscriber.get_logger().info('Keyboard interrupt, shutting down.')

    # Clean up on shutdown
    rgbd_subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
