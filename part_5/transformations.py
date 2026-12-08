import cv2.typing
import numpy as np
from scipy.spatial.transform import Rotation

from part_2.partial_forward_kinematics import partial_forward_kinematics

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
parameters = cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

latest_realsense_to_base_link = np.array(
    [[ 0.45983732, -0.88798477, -0.00571799, 0.13383444],
     [-0.80889571, -0.41620742, -0.41528196, 0.28460127],
     [ 0.36638418,  0.1955874,  -0.90967478, 0.46723946],
     [ 0.,          0.,          0.,          1.        ]]
)

onboard_to_joint_4 = np.array([[1, 0, 0, -0.06],
                               [0, 1, 0, 0],
                               [0, 0, 1, -0.05],
                               [0, 0, 0, 1]])

def detect(image: cv2.typing.MatLike) -> dict[int, np.ndarray]:
    if image is None or np.asarray(image).size == 0:
        raise ValueError("Images must not be empty")

    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return {}

    return {
        int(marker_id): np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
        for marker_id, marker_corners in zip(ids.flatten(), corners)
    }

def estimate_pose(corners: np.ndarray, intrinsic_matrix: np.ndarray, distortion: np.ndarray, aruco_side_length_meters: float | int, marker_id: int) -> np.ndarray:
    half_side = float(aruco_side_length_meters) / 2
    
    # IPPE_SQUARE requires this order, corresponding to the detected corners:
    # top-left, top-right, bottom-right, bottom-left.
    object_points = np.array(
        [
            [-half_side, half_side, 0],
            [half_side, half_side, 0],
            [half_side, -half_side, 0],
            [-half_side, -half_side, 0],
        ],
        dtype=np.float64,
    )
    
    success, rvec, tvec = cv2.solvePnP(object_points, corners, np.asarray(intrinsic_matrix, dtype=np.float64), None if distortion is None else np.asarray(distortion, dtype=np.float64), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not success:
        raise ValueError(f"Could not estimate pose of ArUco tag {marker_id}")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = cv2.Rodrigues(rvec)[0]
    transform[:3, 3] = tvec.reshape(3)
    return transform

def camera_to_camera(onboard_image: cv2.typing.MatLike, realsense_image: cv2.typing.MatLike, onboard_intrinsic_matrix: np.ndarray, onboard_dist: np.ndarray, realsense_intrinsic_matrix: np.ndarray, realsense_dist: np.ndarray, aruco_side_length_meters: float | int) -> np.ndarray:
    """
    Given two images with the same ArUco tag at the same position, this returns the transformation from the
    RealSense camera to the onboard camera. This can then be paired with forward kinematics to determine the position
    of the RealSense camera to the robot base frame
    
    :param onboard_image: Image from the onboard camera
    :param realsense_image: Image from the RealSense camera
    :param onboard_intrinsic_matrix: Onboard camera intrinsic matrix
    :param onboard_dist: Onboard camera distortion coefficients
    :param realsense_intrinsic_matrix: RealSense camera intrinsic matrix
    :param realsense_dist: RealSense camera distortion coefficients
    :param aruco_side_length_meters: Length of the sides of the ArUco tag, in meters
    :return: A homogeneous matrix encoding a transformation from the RealSense camera to the onboard camera
    """

    onboard_markers = detect(onboard_image)
    realsense_markers = detect(realsense_image)
    shared_ids = onboard_markers.keys() & realsense_markers.keys()
    if not shared_ids:
        raise ValueError("No matching ArUco tag detected in both images")

    marker_id = min(shared_ids)

    # solvePnP returns transforms from the marker frame to each camera frame.
    onboard_from_marker = estimate_pose(onboard_markers[marker_id], onboard_intrinsic_matrix, onboard_dist, aruco_side_length_meters, marker_id)
    realsense_from_marker = estimate_pose(realsense_markers[marker_id], realsense_intrinsic_matrix, realsense_dist, aruco_side_length_meters, marker_id)

    return onboard_from_marker @ np.linalg.inv(realsense_from_marker)

def rotation_translation_to_homogeneous_matrix(rotation: Rotation, translation: np.ndarray) -> np.ndarray:
    homogeneous_mat = np.eye(4, dtype=np.float64)
    homogeneous_mat[:3, :3] = rotation.as_matrix()
    homogeneous_mat[:3, 3] = translation[:, 0]
    
    return homogeneous_mat

def realsense_to_base_frame(realsense_to_onboard: np.ndarray, joint_angles: np.ndarray) -> np.ndarray:
    """
    Given the homogeneous transform matrix from the RealSense to the onboard camera and joint angles for the current
    pose in which that transform matrix was taken, this function calculates the homogeneous transformation from the 
    RealSense to the robot base frame
    
    :param realsense_to_onboard: Homogeneous transform matrix from the RealSense to the onboard camera
    :param joint_angles: 5x1 vector of joint angles for the arm
    :return: The Homogeneous transform matrix from the RealSense to the Dofbot base frame
    """
    
    rotation, translation = partial_forward_kinematics(joint_angles, 0, 4)
    
    joint_4_to_base_link = rotation_translation_to_homogeneous_matrix(rotation, translation)
    realsense_to_base_link = joint_4_to_base_link @ onboard_to_joint_4 @ realsense_to_onboard
    return realsense_to_base_link
    