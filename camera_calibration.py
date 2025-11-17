from math import dist
import cv2
import numpy as np
from cv2 import aruco

class Camera_Calibration:
    def __init__(self):
        pass

    def detect_marker(self, img, marker_type=cv2.aruco.DICT_5X5_50, show=False):
        aruco_dict = cv2.aruco.getPredefinedDictionary(marker_type)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, rejected = detector.detectMarkers(img)
        
        if show:
            output_img = img.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(output_img, corners, ids)
            if len(rejected) > 0:
                cv2.aruco.drawDetectedMarkers(output_img, rejected, borderColor=(100, 0, 240))

            cv2.imshow("Detected ArUco markers", output_img)
            cv2.waitKey(0)   # press any key to close
            cv2.destroyAllWindows()
        
        return corners, ids, rejected
    
    def detect_marker_charuco(self, img, marker_type=cv2.aruco.DICT_5X5_50, show=False):
        """
        Detect ChArUco board in an image.
        
        Args:
            img (np.ndarray): Input image (BGR or grayscale)
            marker_type (int): ArUco dictionary type
            show (bool): If True, draw detected markers and corners
        
        Returns:
            dict: {
                'charuco_corners': np.ndarray of detected ChArUco corners, 
                'charuco_ids': np.ndarray of corner IDs,
                'marker_corners': list of detected ArUco corners, (turple(np.ndarray(1, 4, 2)))
                'marker_ids': np.ndarray of marker IDs
            }
        """

        # Create dictionary and detector parameters
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape
        aruco_dict = aruco.getPredefinedDictionary(marker_type)
        parameters = aruco.DetectorParameters()
        board = cv2.aruco.CharucoBoard((5, 5), squareLength=0.02, markerLength=0.015, dictionary=aruco_dict)
        detector = cv2.aruco.CharucoDetector(board)

        charucoCorners, charucoIds, markerCorners, markerIds = detector.detectBoard(img)

        # Optional: draw results
        if show:
            output = img.copy()
            if markerIds is not None:
                aruco.drawDetectedMarkers(output, markerCorners, markerIds)
            if charucoIds is not None:
                cv2.aruco.drawDetectedCornersCharuco(output, charucoCorners, charucoIds)
            cv2.imwrite("charuco_detection_output.png", output)
        
        return {
            'charuco_corners': charucoCorners,
            'charuco_ids': charucoIds,
            'marker_corners': markerCorners,
            'marker_ids': markerIds,
            'board': board,
            'img_shape': img_shape
        }

    def estimate_camera_pos_charuco(self, charuco_corners, K, dist, L, size):
        h, w = size
        obj_points = np.zeros((h * w, 3), np.float32)
        obj_points[:, :2] = np.mgrid[0:w, 0:h].T.reshape(-1, 2)
        obj_points *= L

        img_pts = charuco_corners

        ok, rvec, tvec = cv2.solvePnP(
            obj_points, img_pts, K, dist,
            flags=cv2.SOLVEPNP_IPPE
        )
        if not ok:
            raise RuntimeError("solvePnP failed")

        projected_points, _ = cv2.projectPoints(obj_points, rvec, tvec, K, dist)

        error = cv2.norm(img_pts, projected_points, cv2.NORM_L2) / len(projected_points)
        

        R, _ = cv2.Rodrigues(rvec)
        T_C_M = np.eye(4, dtype=np.float64)
        T_C_M[:3, :3] = R
        T_C_M[:3, 3]  = tvec.ravel()
        return T_C_M, error

    def estimate_camera_pose(self, corners, marker_length, K, dist):
        """
        Returns T_C<-M (camera relative to marker): 4x4
        corners: (4,2) or (1,4,2)
        marker_length: full outer black-border side length (meters)
        """
        L = float(marker_length)
        obj_points = np.array([
            [-L/2,  L/2, 0],
            [ L/2,  L/2, 0],
            [ L/2, -L/2, 0],
            [-L/2, -L/2, 0]
        ], dtype=np.float32)

        if corners.ndim == 3:   # (1,4,2)
            img_pts = corners.squeeze(0)
        else:                   # (4,2)
            img_pts = corners
        assert img_pts.shape == (4,2), f"corners shape {img_pts.shape} != (4,2)"

        ok, rvec, tvec = cv2.solvePnP(
            obj_points, img_pts, K, dist,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            raise RuntimeError("solvePnP failed")

        R, _ = cv2.Rodrigues(rvec)
        T_C_M = np.eye(4, dtype=np.float64)
        T_C_M[:3, :3] = R
        T_C_M[:3, 3]  = tvec.ravel()
        return T_C_M

    def calibrate_hand_eye(self, robot_poses, camera_poses, method=cv2.CALIB_HAND_EYE_TSAI):
        """
        robot_poses: list of T_B<-E (4x4)
        camera_poses: list of T_C<-M (4x4)
        returns R_cam2gripper, t_cam2gripper for T_E<-C
        """
        R_gripper2base = [T[:3,:3] for T in robot_poses]
        t_gripper2base = [T[:3, 3] for T in robot_poses]
        R_target2cam   = [T[:3,:3] for T in camera_poses]
        t_target2cam   = [T[:3, 3] for T in camera_poses]

        res = cv2.calibrateRobotWorldHandEye(
            R_target2cam, t_target2cam,
            R_gripper2base, t_gripper2base,
            method=method
        )
        if len(res) == 5:
            R_base2world, t_base2world, R_gripper2cam, t_gripper2cam, reprojErr = res
        else:
            R_base2world, t_base2world, R_gripper2cam, t_gripper2cam = res
            reprojErr = None
        return R_gripper2cam, t_gripper2cam
    
    def calibrate_hand_eye_v2(self, new_r_base, new_t_base, r_pattern,
                       t_pattern, method=cv2.CALIB_HAND_EYE_TSAI):
        r,t = cv2.calibrateHandEye(
            new_r_base, new_t_base,
            r_pattern, t_pattern,
            method=method
        )
        return r,t
    

    
