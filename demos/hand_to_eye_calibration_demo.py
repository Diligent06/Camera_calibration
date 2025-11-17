import os
import json
from os.path import join
import random
import sys

import transforms3d
sys.path.append(os.getcwd())

from camera_calibration import Camera_Calibration

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

calibrator = Camera_Calibration()

root_dir = '/home/pc/workspace/pyorbbecsdk/point_clouds'
save_points_dir = os.path.join(root_dir, "multicam_point_cloud")
save_calib_dir = os.path.join(root_dir, "calib")

CAMERA_SERIAL = 'CP053530008B'

current_idx = 1

data_dir_list = [f'data/hand_to_eye_calibration/']

calib_path = f'./data/camera_instrinsic/orb_camera_intrinsic_{CAMERA_SERIAL}.npz'
npz_file = np.load(calib_path)
cam_K = npz_file['K']
cam_dist = npz_file['dist']

robot_poses = []
img_list = []
for idx, data_dir in enumerate(data_dir_list):
    data_items = [item for item in os.listdir(data_dir) if item.endswith('.json')]
    data_items = sorted(data_items, key=lambda x: int(x.split('_')[-1].split('.')[0]))
    
    all_corners = []
    base2gripper_R = []
    base2gripper_T = []
    for i, json_item in enumerate(data_items):
        # robot pose
        robot_pose_path = join(data_dir,json_item)
        with open(robot_pose_path, 'r') as f:
            robot_pose = json.load(f)
            tran = np.array(robot_pose['tran'])
            rot = np.array(robot_pose['rot'])
            base2gripper = np.eye(4)
            base2gripper[:3, :3] = rot
            base2gripper[:3, 3] = tran
            base2gripper = np.linalg.inv(base2gripper)
        # image and corners
        img_list.append(robot_pose_path.replace('.json', '.png').replace('ee_link_base_pose_', 'saved_color_image_'))

        base2gripper_R.append(base2gripper[:3, :3])
        base2gripper_T.append(base2gripper[:3, 3])
        robot_poses.append(base2gripper)
    
charucoCorners_list = []

for img in img_list:
    image = cv2.imread(img)
    result = calibrator.detect_marker_charuco(image, cv2.aruco.DICT_4X4_50, True)
    charucoCorners = result['charuco_corners']
    charucoCorners = charucoCorners
    
    charucoCorners_list.append(charucoCorners)

error_list = []
board_pose_list = []

for i in range(len(charucoCorners_list)):
    T_C_M, error = calibrator.estimate_camera_pos_charuco(charucoCorners_list[i], cam_K, cam_dist, 0.02, (4,4))
    error_list.append(error)
    board_pose_list.append(T_C_M)
    
R_gripper2cam, t_griper2cam = calibrator.calibrate_hand_eye(robot_poses, board_pose_list, method=cv2.CALIB_HAND_EYE_TSAI)

print("R_gripper2cam:\n", R_gripper2cam)
print("t_griper2cam:\n", t_griper2cam)
    

    