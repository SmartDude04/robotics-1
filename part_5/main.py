import json
import time

import cv2
import numpy as np
from ollama import Message
from scipy.spatial.transform import Rotation

from part_1.forward_kinematics import forward_kinematics
from part_2.inverse_kinematics import inverse_kinematics
from part_2.partial_forward_kinematics import partial_forward_kinematics
from part_5.arm_client import ArmClient
from part_5.calibration_data import latest_realsense_to_base_link
from part_5.generate_vlm_message import generate_vlm_message
from part_5.realsense import Realsense
from part_5.sam_client import Sam
from part_5.skills import forward_kinematics_, execute_inverse_kinematics
from part_5.transformations import onboard_to_joint_4, rotation_translation_to_homogeneous_matrix
from vlm import Vlm, construct_message

execute_inverse_kinematics(45, np.atleast_2d([0.011, 0.246, 0.054]).T)
exit()

def main() -> None:
    print("Starting VLM...")
    vlm = Vlm()
    print("VLM started")
    
    while (current_user_input_str:= input("Enter your message to the model, then press Enter. To exit, type e then press Enter: ")) != "e":
        current_input_json: dict = {
            "message": current_user_input_str
        }
        current_message: Message | None = construct_message(json.dumps(current_input_json))

        while True:
            if current_message is None:
                # TODO: This means the model has finished this prompt
                # TODO: Print the output of "finished" since that is the only way the model can get here
                break
            
            print(f"Sending message to VLM: {current_message.content}")
            input("Press Enter to send: ")
            vlm_response_message = vlm.chat(current_message)
            print(f"Received message: {vlm_response_message.content}")
            print(f"Thinking: {vlm_response_message.thinking}")
            current_message = generate_vlm_message(vlm_response_message)
            
        # TODO: Fix arm moving opening the gripper
        # TODO: Add a sense of scale inside the system prompt

if __name__ == "__main__":
    main()