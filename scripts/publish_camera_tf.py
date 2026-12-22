#!/usr/bin/env python3

'''
This script publishes the TF transform from the robot's end-effector (gripperStator)
to the RealSense camera_link frame, based on hand-eye calibration results.

Usage:
    conda deactivate
    source /opt/ros/humble/setup.bash
    python3 publish_camera_tf.py

The RealSense driver publishes its own internal TF tree:
    camera_link -> camera_depth_frame -> camera_depth_optical_frame
    camera_link -> camera_color_frame -> camera_color_optical_frame

This script bridges the robot TF tree to the camera TF tree by publishing:
    gripperStator -> camera_link

This connects both trees so that transforms from world to camera_depth_optical_frame
can be resolved.
'''

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

CALIB_FILE = Path(__file__).resolve().with_name("calibration_result.txt")

# Robot end-effector frame (parent)
PARENT_FRAME = "gripperStator"
# RealSense camera_link frame (child) - this is the root of the RealSense TF tree
CAMERA_LINK_FRAME = "camera_link"


def load_extrinsics(path):
    """
    Load hand-eye calibration results.
    Expected file format:
        R_cam2ee: [[...],[...],[...]]
        t_cam2ee: [[x],[y],[z]]
    
    Returns the transform from camera frame to end-effector frame.
    """
    with open(path, "r") as f:
        text = f.read()

    # --- Parse Rotation matrix ---
    R_str = text.split("R_cam2ee:")[1].split("t_cam2ee")[0].strip()
    R_str = R_str.replace("[", "").replace("]", "")
    R_vals = np.fromstring(R_str, sep=" ")
    R_cam2ee = R_vals.reshape((3, 3))

    # --- Parse translation vector ---
    t_str = text.split("t_cam2ee:")[1].strip()
    t_str = t_str.replace("[", "").replace("]", "")
    t_vals = np.fromstring(t_str, sep=" ")
    t_cam2ee = t_vals.reshape((3, 1))

    return R_cam2ee, t_cam2ee


def invert_transform(R_parent_child, t_parent_child):
    """Invert a transform expressed as rotation matrix + translation vector."""
    R_child_parent = R_parent_child.T
    t_child_parent = -R_parent_child.T @ t_parent_child
    return R_child_parent, t_child_parent


class CameraTFPublisher(Node):
    def __init__(self):
        super().__init__("camera_tf_publisher")

        self.br = StaticTransformBroadcaster(self)

        # Load calibration file (cam -> ee)
        R_cam2ee, t_cam2ee = load_extrinsics(CALIB_FILE)
        self.get_logger().info("Loaded extrinsics from calibration_result.txt")

        # We need ee -> cam (i.e., gripperStator -> camera_link)
        R_ee2cam, t_ee2cam = invert_transform(R_cam2ee, t_cam2ee)

        # Build transform gripperStator -> camera_link
        quat = R.from_matrix(R_ee2cam).as_quat()  # x,y,z,w

        stamp = self.get_clock().now().to_msg()

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = PARENT_FRAME
        tf.child_frame_id = CAMERA_LINK_FRAME

        tf.transform.translation.x = float(t_ee2cam[0])
        tf.transform.translation.y = float(t_ee2cam[1])
        tf.transform.translation.z = float(t_ee2cam[2])

        tf.transform.rotation.x = float(quat[0])
        tf.transform.rotation.y = float(quat[1])
        tf.transform.rotation.z = float(quat[2])
        tf.transform.rotation.w = float(quat[3])

        # Publish static transform immediately
        self.br.sendTransform(tf)
        self.get_logger().info(
            f"✅ Published static TF: {PARENT_FRAME} → {CAMERA_LINK_FRAME}"
        )
        self.get_logger().info(
            "The RealSense TF tree should now be connected to the robot TF tree."
        )
        self.get_logger().info(
            "Transforms like world → camera_depth_optical_frame should now be available."
        )


def main(args=None):
    rclpy.init(args=args)
    node = CameraTFPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()