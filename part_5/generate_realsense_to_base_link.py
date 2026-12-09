import cv2

from part_5.arm_client import ArmClient
from part_5.calibration_data import *
from part_5.realsense import Realsense
from part_5.transformations import camera_to_camera, realsense_to_base_frame

arm_client = ArmClient()
realsense = Realsense()

arm_client.set_joint_angles([90, 60, 45, 25, 90, 90], 1000)
onboard_image = arm_client.capture_image()
realsense_image = realsense.get_images()[0]

# cv2.imwrite("onboard_image.png", onboard_image)
# cv2.imwrite("realsense_image.png", realsense_image)

realsense_to_onboard = camera_to_camera(onboard_image, realsense_image, onboard_intrinsic_matrix, onboard_distortion_coefficients, realsense_intrinsic_matrix, realsense_distortion_matrix, 0.04)
realsense_to_base_link = realsense_to_base_frame(realsense_to_onboard, arm_client.get_joint_angles())

print(realsense_to_base_link)