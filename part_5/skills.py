import time
from typing import Literal

import cv2.typing
import numpy as np
from scipy.spatial.transform import Rotation

from part_1.forward_kinematics import forward_kinematics
from part_2.inverse_kinematics import inverse_kinematics
from part_5.arm_client import ArmClient
from part_5.realsense import Realsense

arm_client = ArmClient()
realsense = Realsense()


def get_onboard_rgb() -> cv2.typing.MatLike:
    return arm_client.capture_image()

def get_realsense_rgb() -> cv2.typing.MatLike:
    return realsense.get_images()[0]

def get_realsense_depth() -> cv2.typing.MatLike:
    return cv2.applyColorMap(cv2.convertScaleAbs(realsense.get_images()[1], alpha=0.03), cv2.COLORMAP_JET)

def get_realsense_transform_at_point(depth_image: cv2.typing.MatLike, x_pixel: int, y_pixel: int) -> np.ndarray:
    return realsense.transform_at_point(depth_image, x_pixel, y_pixel)

def forward_kinematics_() -> tuple[Rotation, np.ndarray]:
    return forward_kinematics(arm_client.get_joint_angles())

def plan_inverse_kinematics(gripper_pitch_degrees: int, desired_translation: np.ndarray) -> tuple[Rotation, np.ndarray]:
    desired_rotation = Rotation.from_euler("x", -gripper_pitch_degrees, degrees=True) * Rotation.from_euler("xyz", [90, 0, -90], degrees=True)
    current_joint_angles = arm_client.get_joint_angles()
    joint_angles = inverse_kinematics(current_joint_angles, desired_translation, desired_rotation)
    
    return forward_kinematics(joint_angles)

def execute_inverse_kinematics(gripper_pitch_degrees: int, desired_translation: np.ndarray) -> tuple[Rotation, np.ndarray]:
    desired_rotation = Rotation.from_euler("x", -gripper_pitch_degrees, degrees=True) * Rotation.from_euler("xyz", [90, 0, -90], degrees=True)
    current_joint_angles = arm_client.get_joint_angles()
    joint_angles = inverse_kinematics(current_joint_angles, desired_rotation, desired_translation)

    _ = arm_client.set_joint_angles(joint_angles[:, 0].tolist(), 5000)
    
    # Let the arm rest
    time.sleep(1000)
    
    return forward_kinematics(arm_client.get_joint_angles())

def close_gripper() -> Literal["contact_detected", "fully_closed", "timeout"]:
    return arm_client.close_gripper()

def open_gripper() -> np.ndarray:
    return arm_client.open_gripper()