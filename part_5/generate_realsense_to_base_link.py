import numpy as np

from part_5.arm_client import ArmClient
from part_5.realsense import Realsense
from part_5.transformations import camera_to_camera, realsense_to_base_frame

onboard_intrinsic_matrix = np.array([[985.32043234,   0.        , 374.256461  ],
                                     [  0.        , 985.59535383, 200.99414684],
                                     [  0.        ,   0.        ,   1.        ]])
onboard_distortion_coefficients = np.array([[-0.47165287,  1.05148073,  0.00555011,  0.00768239, -4.30817971]])

realsense_intrinsic_matrix = np.array([[1.39004454e+03, 0.00000000e+00, 9.66010516e+02],
                                       [0.00000000e+00, 1.38940929e+03, 5.19102756e+02],
                                       [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
realsense_distortion_matrix = np.array([[ 0.13743316, -0.43710402,  0.00219116,  0.00280178,  0.3299688 ]])

arm_client = ArmClient()
realsense = Realsense()

realsense_to_onboard = camera_to_camera(arm_client.capture_image(), realsense.get_images()[0], onboard_intrinsic_matrix, onboard_distortion_coefficients, realsense_intrinsic_matrix, realsense_distortion_matrix, 0.04)
realsense_to_base_link = realsense_to_base_frame(realsense_to_onboard, arm_client.get_joint_angles())
print(realsense_to_base_link)