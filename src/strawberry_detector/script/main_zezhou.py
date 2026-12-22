import numpy as np
from scipy.stats import trim_mean, tmax, tmin
import torch
import sys, os
from typing import List
 
import rclpy
from rclpy.node import Node
import rclpy.time
from cv_bridge import CvBridge
import cv2
from vision_msgs.msg import Detection3DArray, Detection3D, BoundingBox3D
from realsense2_camera_msgs.msg import RGBD
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from geometry_msgs.msg import TransformStamped
from custom_srvs.srv import Detection3dArray as ServiceDetection3dArray
import scipy.spatial.transform as Transform
 
from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
 
from ament_index_python.packages import get_package_share_directory
 
cv2.namedWindow("Display", cv2.WINDOW_AUTOSIZE)
 
class RGBDSubscriber(Node):
    def __init__(self):
        super().__init__('strawberry_detector')
 
        self.publisher_ = self.create_publisher(Detection3DArray, '/shoulder_eye/bbox3d', 10)
       
        self.subscription = self.create_subscription(
            RGBD,
            '/camera/camera/rgbd',
            self.image_callback,
            1)
 
        self.bridge = CvBridge()
        self.rgbd_image: RGBD = None
        self.transform: TransformStamped = None
 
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
        # self.process_timer = self.create_timer(
        #     0.2,
        #     self.process_image_callback
        # )
 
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
        if self.rgbd_image is None or self.transform is None:
            print("no image or transform available")
            # publish empty msg
            detection_msg = Detection3DArray()    
            detection_msg.header.frame_id = "world"
            self.publisher_.publish(detection_msg)
           
            self.rgbd_image = None
            self.transform = None
            return detection_msg
       
        try:
            # Convert ROS Image message to OpenCV image
            rgb_image = self.bridge.imgmsg_to_cv2(self.rgbd_image.rgb, desired_encoding='bgr8')
            depth_image = self.bridge.imgmsg_to_cv2(self.rgbd_image.depth)
           
            cv2.imshow("Display", rgb_image)
            cv2.waitKey(1)
 
            k_matrix = np.array(self.rgbd_image.rgb_camera_info.k, dtype=np.float32).reshape(3, 3)
            k_inv =  np.linalg.inv(k_matrix)
           
            centers, sizes = self.get_strawberry_locations(rgb_image, depth_image, k_inv)
 
            if centers is not None:
                detection_msg = self.publish_detection(
                    np.array(centers),
                    np.array(sizes),
                    self.transform,
                    self.rgbd_image.header.stamp)
            else:
                detection_msg = Detection3DArray()    
                detection_msg.header.frame_id = "world"
                self.publisher_.publish(detection_msg)
 
            self.frame_id += 1
            self.rgbd_image = None
            self.transform = None
 
            return detection_msg
           
        except Exception as e:
            exc_type, exc_obj, exc_tb = sys.exc_info()
            self.get_logger().error(f'Error processing image: {e}, line {exc_tb.tb_lineno}')
 
            detection_msg = Detection3DArray()    
            detection_msg.header.frame_id = "world"
            self.publisher_.publish(detection_msg)
 
            self.rgbd_image = None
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
 
        if transform is not None:
            rotation = Transform.Rotation.from_quat([
                transform.transform.rotation.w,
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z
                ],
                scalar_first=True
            ).as_matrix()
            translation = np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z
                ]
            )
 
        # Convert each point to a geometry_msgs/Point message
        for p, s in zip(centers, sizes):
            detection = Detection3D()      
            detection.header = msg.header
 
            if transform is not None:
                p = rotation @ p + translation
 
            detection.bbox.center.position.x = p[0]
            detection.bbox.center.position.y = p[1]
            detection.bbox.center.position.z = p[2]
 
            detection.bbox.size.x = s[0]
            detection.bbox.size.y = s[1]  
            detection.bbox.size.z = s[2]
 
            detection.bbox.center.orientation.w = 0.7071068
            detection.bbox.center.orientation.x = 0.7071068
            detection.bbox.center.orientation.y = 0.0
            detection.bbox.center.orientation.z = 0.0
 
            msg.detections.append(detection)      
       
        self.publisher_.publish(msg)
        self.get_logger().info(f"{len(centers)} strawberries detected")
        return msg
 
 
    def get_strawberry_locations(self, rgb_image, depth_image, k_inv):
        masks_list, _ = self.image_processing(rgb_image)
        if masks_list is not None:
            centers = []
            sizes = []
            z_size = 0.03
            for mask in masks_list:
                uvs = np.argwhere(
                    np.logical_and(np.logical_and(mask > 0, depth_image > 200), depth_image < 1000))
                vus = uvs[:, [1, 0]]
                u, v = uvs[:, 0], uvs[:, 1]
 
                depths = depth_image[u, v] / 1000
 
                pixels = np.column_stack([vus, np.ones(vus.shape[0])]).astype(np.float32)
                k_inv_p = k_inv @ pixels.T
                pixel_points = k_inv_p * depths
 
                # Ensure pixel_points is sorted by x and y coordinates separately
                x_ordered = np.sort(pixel_points[0, :])  # Sort x coordinates
                y_ordered = np.sort(pixel_points[1, :])  # Sort x coordinates
 
                # Calculate the number of points to keep (80% of the data)
                n_points = pixel_points.shape[1]
                n_keep = int(n_points * 0.80)
 
                # Determine the start and end indices for trimming
                start_idx = n_points // 10  # 10% of total points
                end_idx = start_idx + n_keep  # Start index plus 80% of the points
 
                trimmed_x = x_ordered[start_idx:end_idx]
                trimmed_y = y_ordered[start_idx:end_idx]
 
                x_size = np.max(trimmed_x) - np.min(trimmed_x)
                y_size = np.max(trimmed_y) - np.min(trimmed_y)
 
                sizes.append(np.array([x_size, y_size, z_size]))
 
                # xyz = np.apply_along_axis(trim_mean, 1, pixel_points, 0.2)
                xyz = np.median(pixel_points, axis=1)
                print("object detected at: \n", xyz)
                centers.append(xyz)
 
            return centers, sizes
        return None, None
       
       
    def image_processing(self, frame):
        results = self.yolo_model.track(source=frame, persist=True, conf=0.6, verbose=False)
        masks_list = []
        bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        if bboxes is None or bboxes.shape[0] == 0:
            self.get_logger().warn("strawberry not detected")
            return None, None
 
        # ids = results[0].boxes.id.cpu().numpy().astype(int)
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
 
        return masks_list, None
 
 
    def image_callback(self, msg: RGBD):
        self.rgbd_image = msg
        try:
           self.transform = self.tf_buffer.lookup_transform(
                "world",
                "eye_in_hand_camera",
                rclpy.time.Time())
        except:
            self.get_logger().info(
                f"could not transform detection from 'eye_in_hand_camera' to 'world'")
            return
 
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
 
 