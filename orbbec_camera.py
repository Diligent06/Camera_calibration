import os
from os.path import join

import cv2
from pyorbbecsdk import Config, Pipeline, OBSensorType, OBFormat, FrameSet, VideoStreamProfile
from pyorbbecsdk import OBError, Context
from pyorbbecsdk import *
from orbbec_utils import frame_to_bgr_image
import numpy as np


class Orbbec_Camera():
    def __init__(self, serial:str | None = None, resolution=(1920, 1080), depth_reso=None):
        
        # modified by hr=============
        self.ctx = Context()
        devs = self.ctx.query_devices()

        if len(devs) == 0:
            raise RuntimeError('no device connected')
        
        print(f'detected {len(devs)} devices')
        self.dev = None
        self.dev = devs.get_device_by_serial_number(serial)
        self.serial = serial
        self.resolution = resolution

        if self.dev is None:
            raise RuntimeError(f"Camera with Serial '{serial}' not found")
        
        self.pipeline = Pipeline(self.dev)
        config = Config()
        try:
            profile_list = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            try:
                color_profile: VideoStreamProfile = \
                    profile_list.get_video_stream_profile(self.resolution[0], self.resolution[1], OBFormat.RGB, 30)
            except OBError as e:
                print(e)
                color_profile = profile_list.get_default_video_stream_profile()
                print("color profile: ", color_profile)
            config.enable_stream(color_profile)
        except Exception as e:
            print(e)
            return
        self.color_profile = color_profile
        if depth_reso is not None:
            try:
                profile_list = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                if profile_list is not None:
                    if depth_reso is not None:
                        depth_profile = profile_list.get_video_stream_profile(depth_reso[0], depth_reso[1], OBFormat.Y16, 30)
                    else:
                        depth_profile = profile_list.get_default_video_stream_profile()

                config.enable_stream(depth_profile)
            except Exception as e:
                print(e)

        print('start pipeline')
        self.pipeline.enable_frame_sync()
        self.pipeline.start(config)
        print('end pipeline')
        self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
        self.point_cloud_filter = PointCloudFilter()
        # init camera parameters
        self.cam_K, self.cam_dist = self.get_intrisic_matrix()
    
    def __del__(self):
        self.pipeline.stop()

    def get_color_image(self, timeout_ms: int = 100):
        frames: FrameSet = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            print("no frame received")
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        # covert to RGB format
        color_image = frame_to_bgr_image(color_frame)
        return color_image
    
    def get_point_cloud(self, save_path, timeout_ms: int = 100, max_iter=30, min_iter=15):
        iter = 0
        align_filter = AlignFilter(align_to_stream=OBStreamType.DEPTH_STREAM)
        point_cloud_filter = PointCloudFilter()
        point_cloud_filter.set_create_point_format(OBFormat.RGB_POINT)
        while iter < max_iter:
            frames: FrameSet = self.pipeline.wait_for_frames(timeout_ms)
            if frames is None:
                continue
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if depth_frame is not None and color_frame is not None and iter >= min_iter:
                break
            iter += 1
        if iter == max_iter:
            print("no frame received")
            return None
        frame = align_filter.process(frames)
        point_format = OBFormat.RGB_POINT
        point_cloud_filter.set_create_point_format(point_format)
        point_cloud_frame = point_cloud_filter.process(frame)
        # from IPython import embed; embed()
        save_point_cloud_to_ply(save_path, point_cloud_frame)
        return True

    def get_depth_image(self, timeout_ms: int = 100):
        frames: FrameSet = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            return None
        depth_frame = frames.get_depth_frame()
        if depth_frame is None:
            return None
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        scale = depth_frame.get_depth_scale()

        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))

        depth_data = depth_data.astype(np.float32) * scale
        depth_data = depth_data.astype(np.uint16)
        return depth_data
    
    def get_undistorted_color_image(self, timeout_ms: int = 100):
        frames: FrameSet = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        # covert to RGB format
        color_image = frame_to_bgr_image(color_frame)
        h, w = color_image.shape[:2]
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(self.cam_K, self.cam_dist, (w, h), 1, (w, h))
        undistorted_color_image = cv2.undistort(color_image, self.cam_K, self.cam_dist, None, newcameramtx)
        return undistorted_color_image

    def get_intrisic_matrix(self):
        K = np.zeros((3,3))
        K[0,0] = self.color_profile.get_intrinsic().fx
        K[1,1] = self.color_profile.get_intrinsic().fy
        K[0, 2] = self.color_profile.get_intrinsic().cx
        K[1, 2] = self.color_profile.get_intrinsic().cy
        K[2, 2] = 1.0
        color_distortion = [self.color_profile.get_distortion().k1, self.color_profile.get_distortion().k2, \
                            self.color_profile.get_distortion().p1, self.color_profile.get_distortion().p2, \
                            self.color_profile.get_distortion().k3]
        return K, np.array(color_distortion)


