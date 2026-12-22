#!/usr/bin/env python3
"""
Visualize RealSense RGB input with YOLO detections overlaid.
This will show what the detector sees and where it thinks strawberries are.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

class DetectionVisualizer(Node):
    def __init__(self):
        super().__init__('detection_visualizer')
        
        # Load YOLO model - use direct path
        model_path = Path(__file__).resolve().parents[1] / 'src/strawberry_detector/resource/yolo_model.pt'
        
        if not model_path.exists():
            self.get_logger().error(f"❌ YOLO model not found at {model_path}")
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
            
        self.yolo_model = YOLO(model_path)
        self.get_logger().info(f"✅ Loaded YOLO model from {model_path}")
        
        self.bridge = CvBridge()
        self.latest_image = None
        
        # Subscribe to RGB camera
        self.rgb_sub = self.create_subscription(
            Image,
            '/camera/camera/color/image_rect_raw',
            self.image_callback,
            1
        )
        
        # Timer to update visualization
        self.timer = self.create_timer(0.5, self.visualize)
        
        self.get_logger().info("📸 Listening to /camera/camera/color/image_rect_raw")
        self.get_logger().info("Press 'q' in the window to quit, 's' to save image")
        
    def image_callback(self, msg):
        self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        
    def visualize(self):
        if self.latest_image is None:
            self.get_logger().info("Waiting for image...")
            return
            
        img = self.latest_image.copy()
        h, w = img.shape[:2]
        
        # Run YOLO detection
        results = self.yolo_model.track(source=img, persist=True, conf=0.6, verbose=False)
        
        if results[0].boxes.id is None:
            self.get_logger().info("No strawberries detected")
            cv2.putText(img, "No strawberries detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            scores = results[0].boxes.conf.cpu().numpy()
            
            self.get_logger().info(f"🍓 Detected {len(boxes)} strawberr{'y' if len(boxes)==1 else 'ies'}")
            
            # Add warning overlay if too many detections
            if len(boxes) > 5:
                warning_text = f"⚠️ {len(boxes)} strawberries detected - may have reachability issues"
                cv2.putText(img, warning_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            for i, (box, score) in enumerate(zip(boxes, scores)):
                x1, y1, x2, y2 = box
                
                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"#{i+1}: {score:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(img, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Draw center point
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(img, (cx, cy), 5, (255, 0, 0), -1)
                
                # Draw pixel coordinates at center
                coord_text = f"({cx},{cy})"
                cv2.putText(img, coord_text, (cx + 10, cy), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                
                self.get_logger().info(f"   Box {i+1}: [{x1},{y1}] -> [{x2},{y2}], center=({cx},{cy}), conf={score:.3f}")
        
        # Add info text
        info_text = f"Image: {w}x{h} | Press 's' to save, 'q' to quit"
        cv2.putText(img, info_text, (10, h - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display
        cv2.imshow("RealSense RGB + YOLO Detections", img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            self.get_logger().info("Quitting...")
            rclpy.shutdown()
        elif key == ord('s'):
            filename = f"/tmp/detection_viz_{np.random.randint(1000, 9999)}.jpg"
            cv2.imwrite(filename, img)
            self.get_logger().info(f"💾 Saved to {filename}")

def main():
    rclpy.init()
    node = DetectionVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
