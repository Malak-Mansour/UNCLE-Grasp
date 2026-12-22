import threading
import time
import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
import rclpy.duration
from rclpy.node import Node
import rclpy.parameter
import rclpy.time
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from builtin_interfaces.msg import Duration
from cv_bridge import CvBridge

import cv2

data_lock = threading.Lock()

ARUCO_DICT = cv2.aruco.DICT_6X6_250
SQUARES_VERTICALLY = 7
SQUARES_HORIZONTALLY = 5
SQUARE_LENGTH = 0.028176
MARKER_LENGTH = SQUARE_LENGTH / 2


class EyeInHandCalibrator(Node):
    def __init__(self):
        super().__init__('hand_in_eye_calibrator')

        # topic names
        self.eye_in_hand_topic = "/camera/camera/color/image_raw"
        self.eye_in_hand_caminfo_topic = "/camera/camera/color/camera_info"

        # tf buffer
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # create subscriptions
        print("registering topic:", self.eye_in_hand_topic)
        hand_in_eye_subscriber = self.create_subscription(
            Image, 
            self.eye_in_hand_topic, 
            self.image_callback,
            10
        )

        hand_in_eye_info_subscriber = self.create_subscription(
            CameraInfo, 
            self.eye_in_hand_caminfo_topic, 
            self.camera_info_callback,
            1
        )

        # data
        self.image_msg: Image = None
        self.rs_ee2base = []
        self.ts_ee2base = []
        self.rs_obj2cam = []
        self.ts_obj2cam = []

        # extra
        self.cv_bridge = CvBridge()
        self.camera_intrinsics = None
        self.board_points = []
        self.image_points = []

    def image_callback(self, msg: Image):
        data_lock.acquire(blocking=True)
        self.image_msg = msg
        data_lock.release()


    def camera_info_callback(self, msg: CameraInfo):
        if (self.camera_intrinsics is None):
            print("received camera intrinsics")
            self.camera_intrinsics = msg.k.reshape([3, 3])
            print(self.camera_intrinsics)


    def record_image(self):
        data_lock.acquire(blocking=True)
        if self.image_msg is None:
            print("no images recieved")
            data_lock.release()
            return
        if self.camera_intrinsics is None:
            print("no camera intrinsics")
            data_lock.release()
            return     
        image: cv2.Mat = self.cv_bridge.imgmsg_to_cv2(self.image_msg)
        stamp = self.image_msg.header.stamp
        data_lock.release()
        # get transformation from the calibration board to the camera
        r_obj2cam, t_obj2cam = self.estimate_pose(image, self.camera_intrinsics, dist_coeffs=None)
        if (r_obj2cam is None or t_obj2cam is None):
            print("image not recorded")
            return
        self.rs_obj2cam.append(r_obj2cam)
        self.ts_obj2cam.append(t_obj2cam)

        transform : TransformStamped
        try:
            target_frame = "world"
            source_frame = "gripperStator"
            while not self.tf_buffer.can_transform(target_frame, source_frame, stamp, rclpy.time.Duration(seconds=0.1)):
                print("waiting for transform")
            transform = self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                stamp)
        except:
            print("could not transform {source_frame} to {target_frame}")
            return

        t_ee2base = np.array([
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z]
            )
        q_ee2base = np.array([
            transform.transform.rotation.w,
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z]
            )
        r_ee2base = Rotation.from_quat(q_ee2base, scalar_first=True).as_rotvec()
        r_ee2base = r_ee2base[:, None]
        t_ee2base = t_ee2base[:, None] 
        self.rs_ee2base.append(r_ee2base)
        self.ts_ee2base.append(t_ee2base)

        print("image recorded")
        print("r_obj2cam: ", r_obj2cam)
        print("t_obj2cam: ", t_obj2cam)
        print("r_ee2base: ", r_ee2base)
        print("t_ee2base: ", t_ee2base)


    def get_calibration_result(self):
        if (len(self.rs_ee2base) < 3):
            print("not enough images...")
            return None, None
        print("calculating...")
        print("rs_ee2base", self.rs_ee2base)
        print("ts_ee2base", self.ts_ee2base)
        print("rs_obj2cam", self.rs_obj2cam)
        print("ts_obj2cam", self.ts_obj2cam)
        R_cam2ee, t_cam2ee = cv2.calibrateHandEye(
            self.rs_ee2base,
            self.ts_ee2base,
            self.rs_obj2cam,
            self.ts_obj2cam
        )

        # calculate reprojection errors
        rs_board2base = []
        ts_board2base = []
        for i in range(len(self.rs_ee2base)):
            R_ee2base = cv2.Rodrigues(self.rs_ee2base[i])[0]
            R_obj2cam = cv2.Rodrigues(self.rs_obj2cam[i])[0]
            R_obj2base = R_ee2base @ R_cam2ee @ R_obj2cam
            r_obj2base = cv2.Rodrigues(R_obj2base)[0]
            rs_board2base.append(r_obj2base.squeeze())
            t = R_ee2base @ R_cam2ee @ self.ts_obj2cam[i] + R_ee2base @ t_cam2ee + self.ts_ee2base[i]
            ts_board2base.append(t.squeeze())

        print("rs_board2base ", np.average(rs_board2base, axis=0), ' ', np.std(rs_board2base, axis=0))
        print("ts_board2base ", np.average(ts_board2base, axis=0), ' ', np.std(ts_board2base, axis=0))

        return R_cam2ee, t_cam2ee


    def estimate_pose(self, undistorted_image, camera_intrinscis, dist_coeffs=None):
        # define the aruco dictionary and charuco board
        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        board = cv2.aruco.CharucoBoard((SQUARES_VERTICALLY, SQUARES_HORIZONTALLY), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
        marker_detector = cv2.aruco.ArucoDetector(dictionary=dictionary)
        borad_detector = cv2.aruco.CharucoDetector(board=board)

        marker_corners, marker_ids, _ = marker_detector.detectMarkers(undistorted_image)
        if marker_ids is not None and len(marker_ids) > 0:
            charuco_corners, charuco_ids, _, _ = borad_detector.detectBoard(
                undistorted_image, 
                markerCorners=marker_corners, 
                markerIds=marker_ids)

            # if enough corners are found, estimate the pose
            if charuco_ids is not None and len(charuco_ids) > 8:
                obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)

                # rvec, tvec transformes points in the object frame to the camera frame
                retval, rvec, tvec = cv2.solvePnP(
                    obj_points, 
                    img_points, 
                    camera_intrinscis,
                    dist_coeffs)

                # if pose estimation is successful, draw the axis
                if retval:
                    self.image_points.append(img_points)
                    self.board_points.append(obj_points)
                    return rvec, tvec
                else:
                    print("solve pnp failed")
                    return None, None
            else:
                print("no board detected")
                return None, None
        else:
            print("no markers detected")
            return None, None


if __name__ == "__main__":
    rclpy.init()
    calibrator = EyeInHandCalibrator()
    thread = threading.Thread(
        target=rclpy.spin, 
        args=(calibrator, ), 
        daemon=False)
    thread.start()
    
    while True:
        key = input("capture image?")
        if (key.lower() != 'e'):
            calibrator.record_image()
        else:
            R_cam2ee, t_cam2ee = calibrator.get_calibration_result()
            print("R_cam2ee: ", R_cam2ee)
            print("t_cam2ee: ", t_cam2ee)
            break
    rclpy.shutdown()
    thread.join()




