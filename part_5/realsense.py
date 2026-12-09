import cv2
import numpy as np
import pyrealsense2 as rs

from part_5.calibration_data import realsense_intrinsic_matrix, realsense_distortion_matrix, \
    latest_realsense_to_base_link


class Realsense:
    def __init__(self):
        # Configure depth and color streams
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)

        # Start streaming
        profile = self.pipeline.start(self.config)

        # Get the depth scale to convert integer values to meters
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        
        # Start an alignment engine that will be able to align the depth to the color (RGB) image
        self.align = rs.align(rs.stream.color)
    
    def get_images(self) -> tuple[cv2.typing.MatLike, cv2.typing.MatLike]:
        """
        Get the RGB and depth images from the RealSense camera
        
        :return: A tuple containing the RGB then Depth images, in that order
        """

        frames = self.pipeline.wait_for_frames()
        
        # Ensure the depth image is aligned to the RGB image
        # This allows a segmentation centroid to be used to find the depth at that point
        frames = self.align.process(frames)
        
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise ValueError("Unable to get a depth or color frame from the RealSense")

        # Convert images to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_HSV)

        depth_colormap_dim = depth_colormap.shape
        color_colormap_dim = color_image.shape

        # If depth and color resolutions are different, resize color image to match depth image for display
        if depth_colormap_dim != color_colormap_dim:
            color_image = cv2.resize(color_image, dsize=(depth_colormap_dim[1], depth_colormap_dim[0]), interpolation=cv2.INTER_AREA)
        
        return color_image, depth_image
    
    def depth_at_point(self, depth_image: cv2.typing.MatLike, x_pos: int, y_pos: int) -> float | int:
        """
        Gets the depth in meters at a point in a depth image
        :param depth_image: Image to use for depth calculation
        :param x_pos: X pixel of the point you wish to use for depth calculation
        :param y_pos: Y pixel of the point you wish to use for depth calculation
        :return: The depth to the desired point, in meters
        """
        
        if depth_image.ndim != 2 or not (0 <= x_pos < depth_image.shape[1] and 0 <= y_pos < depth_image.shape[0]):
            raise ValueError("Point must be inside the aligned depth image")
        return float(depth_image[y_pos, x_pos]) * self.depth_scale

    def transform_at_point(self, depth_image: cv2.typing.MatLike, x_pos: int, y_pos: int) -> np.ndarray:
        depth = self.depth_at_point(depth_image, x_pos, y_pos)
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("Point has no valid depth")

        pixel = np.array([[[x_pos, y_pos]]], dtype=np.float64)
        normalized = cv2.undistortPoints(pixel, np.asarray(realsense_intrinsic_matrix, dtype=np.float64), np.asarray(realsense_distortion_matrix, dtype=np.float64))[0, 0]
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = [normalized[0] * depth, normalized[1] * depth, depth]
        return (latest_realsense_to_base_link @ transform)[:3, 3:4]
        
    def __del__(self):
        self.pipeline.stop()
