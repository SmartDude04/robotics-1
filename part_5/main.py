import json

from ollama import Message

from part_5.generate_vlm_message import generate_vlm_message
from part_5.skills import arm_client, get_onboard_rgb
from vlm import Vlm, construct_message

debug = True
safe_mode = False

def main() -> None:
    print("Starting VLM...")
    vlm = Vlm()
    print("VLM started")
    
    print("Resetting arm to home position...")
    arm_client.set_joint_angles([90, 60, 45, 25, 90, 90], 1000)
    
    
    while (current_user_input_str:= input("Enter your message to the model, then press Enter. To exit, type e then press Enter: ")) != "e":
        current_input_json: dict = {
            "message": current_user_input_str
        }
        current_message: Message | None = construct_message(json.dumps(current_input_json), role="user")

        while True:
            if current_message is None:
                # This means the model has finished this prompt
                print(f"Model finished task. Response: {json.loads(vlm.messages[-1].content)["finished"]}")
                break
            
            if debug:
                print(f"Sending message to VLM: {current_message.content}")
            if safe_mode:
                input("Press Enter to send: ")
                
            vlm_response_message = vlm.chat(current_message)
            
            if safe_mode:
                print(f"Thinking: {vlm_response_message.thinking}")
            if debug:
                print(f"Received message: {vlm_response_message.content}")
            if safe_mode:
                input("Press enter to execute: ")
                
                
            current_message = generate_vlm_message(vlm_response_message)
            
if __name__ == "__main__":
    main()