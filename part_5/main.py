import time 
import numpy as np

from part_1.dofbot_comms import Dofbot
from part_1.forward_kinematics import forward_kinematics
from part_5.dofbot_cam import take_photo


def main() -> None:
    dofbot = Dofbot()
        
    move_joint_angles = np.zeros(shape=(6, 1))
    move_joint_angles[:, 0] = [0, 0, 80, 90, 90, 90]   # adapted from part_1, but not the same joint angles

    for i in range(move_joint_angles.shape[0]):
        dofbot.move_joints(move_joint_angles[:, i:i + 1], 1000)
        time.sleep(0.5)

        for _ in range(11):
            photo_path = take_photo()
        
        measured_joint_angles_column_vector = dofbot.get_joint_angles()
        rotation_matrix, translation_column_vector = forward_kinematics(measured_joint_angles_column_vector)
        
        print(f"{i}: Rotation Matrix, Translation Column Vector:")
        print(rotation_matrix.as_euler("xyz"))
        print(translation_column_vector)
        
        if i != move_joint_angles.shape[1] - 1:
            input("\nPress Enter when ready to move to the next point")

    dofbot.move_joints(np.full((6, 1), 90), 1000)

if __name__ == "__main__":
    main()
