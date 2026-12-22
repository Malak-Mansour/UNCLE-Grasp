#!/usr/bin/env python3
"""
Diagnostic script to check strawberry detection positions and camera setup.
Run this while the detection node is publishing to see if coordinates make sense.
"""

import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection3DArray
import sys

class PositionChecker(Node):
    def __init__(self):
        super().__init__('position_checker')
        self.sub = self.create_subscription(
            Detection3DArray,
            '/grasp_poses',
            self.callback,
            10
        )
        self.get_logger().info("📍 Listening for strawberry detections on /grasp_poses...")
        self.get_logger().info("    Checking if positions are within reachable workspace...")
        
    def callback(self, msg):
        if len(msg.detections) == 0:
            self.get_logger().warn("⚠️  No strawberries detected")
            return
            
        for i, det in enumerate(msg.detections):
            pos = det.bbox.center.position
            self.get_logger().info(f"\n🍓 Strawberry {i+1}:")
            self.get_logger().info(f"   Position: X={pos.x:.3f}, Y={pos.y:.3f}, Z={pos.z:.3f}")
            
            # Check if position is reasonable for a tabletop manipulator
            warnings = []
            if pos.z > 0.8:
                warnings.append(f"⚠️  Z too high ({pos.z:.3f}m > 0.8m) - may be unreachable")
            if pos.z < 0.0:
                warnings.append(f"⚠️  Z negative ({pos.z:.3f}m) - below ground plane!")
            
            distance_xy = (pos.x**2 + pos.y**2)**0.5
            if distance_xy > 0.6:
                warnings.append(f"⚠️  Horizontal distance ({distance_xy:.3f}m) may be too far")
            
            if warnings:
                for w in warnings:
                    self.get_logger().warn(f"   {w}")
            else:
                self.get_logger().info("   ✅ Position looks reasonable")

def main():
    rclpy.init()
    node = PositionChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
