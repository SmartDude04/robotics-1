import time 
import numpy as np

from part_1.dofbot_comms import Dofbot
from part_1.forward_kinematics import forward_kinematics
from part_5.dofbot_cam import photo_capture, photo_clear


def main() -> None:
    dofbot = Dofbot()

    num_positions = 2
    move_joint_angles = np.zeros(shape=(6, num_positions))
    move_joint_angles[:, 0] = [90, 120, 15, 0, 90, 90]   # adapted from part_1, but not the same joint angles
    move_joint_angles[:, 1] = [90, 90, 15, 0, 90, 90]   # adapted from part_1, but not the same joint angles

    photo_clear()

    try:
        for i in range(num_positions):
            dofbot.move_joints(move_joint_angles[:, i:i + 1], 1000)
            time.sleep(0.15)
            photo_path = photo_capture()

            measured_joint_angles_column_vector = dofbot.get_joint_angles()
            if np.isnan(measured_joint_angles_column_vector[:5]).any():
                # if any measured joints are NaN 
                print(f"{i}: ERROR: NaN on joint angles: {measured_joint_angles_column_vector.T}")
            else:
                # if all measured joints are successful
                rotation_matrix, translation_column_vector = forward_kinematics(measured_joint_angles_column_vector)

                print(f"{i}: Rotation Matrix, Translation Column Vector:")
                print(rotation_matrix.as_euler("xyz"))
                print(translation_column_vector)

            if i != num_positions - 1:
                input("\nPress Enter when ready to move to the next point")
    finally:
        dofbot.move_joints(np.full((6, 1), 90), 1000)

if __name__ == "__main__":
    main()
