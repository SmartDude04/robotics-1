import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from part_1.forward_kinematics import forward_kinematics
from part_2.inverse_kinematics import inverse_kinematics
from part_2.partial_forward_kinematics import partial_forward_kinematics
from part_5.arm_client import ArmClient
from part_5.calibration_data import latest_realsense_to_base_link
from part_5.realsense import Realsense
from part_5.sam_client import Sam
from part_5.transformations import onboard_to_joint_4, rotation_translation_to_homogeneous_matrix
from vlm import Vlm, construct_message

vlm = Vlm()
realsense = Realsense()
time.sleep(1)
sam = Sam()
arm_client = ArmClient()

# arm_client.set_joint_angles([90, 90, 0, 90, 90, 90], 1000)
# pfk = partial_forward_kinematics(arm_client.get_joint_angles(), 0, 4)
# hom = rotation_translation_to_homogeneous_matrix(pfk[0], pfk[1])
# print(hom @ onboard_to_joint_4)
# exit()

rgb, depth = realsense.get_images()
cv2.waitKey(1)
res = sam.segment_image(rgb, "A block with a blue top")

cv2.imwrite("rgb.png", rgb)
cv2.imwrite("depth.png", cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET))

print(arm_client.set_joint_angles([90, 90, 90, 90, 90, 90], 1000))

for obj in res:
    cv2.imwrite("test.png", obj.mask_image)
    print(obj)
    print(f"Depth: {realsense.depth_at_point(depth, int(obj.centroid[0]), int(obj.centroid[1]))}")
    t = realsense.transform_at_point(depth, int(obj.centroid[0]), int(obj.centroid[1]))
    print(f"Full transform: {t}")
    
    r = Rotation.from_euler("x", -45, degrees=True) * Rotation.from_euler("xyz", [90, 0, -90], degrees=True)
    
    joint_angles = inverse_kinematics(arm_client.get_joint_angles(), t, r)
    print(joint_angles[:, 0].tolist() + [90])
    input("Ready? Press enter.")
    arm_client.set_joint_angles(joint_angles[:, 0].tolist() + [90.0], 3000)
    print(vlm.chat(construct_message("Does it look like the robot can pick up the block?", image=realsense.get_images()[0])))