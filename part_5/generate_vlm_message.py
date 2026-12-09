import json

from ollama import Message

from part_5.skills import *
from part_5.vlm import construct_message, construct_image


def generate_vlm_message(vlm_response_message: Message) -> Message | None:
    vlm_message_json: dict = {}
    
    try:
        if vlm_response_message.content is None:
            vlm_message_json = {
                "error": "Did not receive a message response."
            }
            return construct_message(json.dumps(vlm_message_json))
        
        try:
            vlm_response_json = json.loads(vlm_response_message.content)
        except Exception as e:
            vlm_message_json = {
                "error": f"Failed to parse JSON response: {e}"
            }
            return construct_message(json.dumps(vlm_message_json))
        
        # More error checking before going into switch statement
        if type(vlm_response_json) != dict:
            vlm_message_json = {
                "error": "JSON was parsed incorrectly"
            }
            return construct_message(json.dumps(vlm_message_json))
        if len(vlm_response_json.keys()) != 1:
            vlm_message_json = {
                "error": f"Received {len(vlm_response_json.keys())} values in JSON when 1 was expected."
            }
            return construct_message(json.dumps(vlm_message_json))
        
        
        # Big switch statement over the possible skills
        if "get_onboard_rgb" in vlm_response_json.keys():
            if type(vlm_response_json["get_onboard_rgb"]) != bool or not vlm_response_json["get_onboard_rgb"]:
                vlm_message_json = {
                    "error": f"Received skill get_onboard_rgb() with invalid value: {vlm_response_json['get_onboard_rgb']}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            image = get_onboard_rgb()
            vlm_message_json = {
                "get_onboard_rgb": "success"
            }
            return construct_message(json.dumps(vlm_message_json), image)
        elif "get_realsense_rgb" in vlm_response_json.keys():
            if type(vlm_response_json["get_realsense_rgb"]) != bool or not vlm_response_json["get_realsense_rgb"]:
                vlm_message_json = {
                    "error": f"Received skill get_realsense_rgb() with invalid value: {vlm_response_json['get_realsense_rgb']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            image = get_realsense_rgb()
            vlm_message_json = {
                "get_realsense_rgb": "success"
            }
            return construct_message(json.dumps(vlm_message_json), image)
        elif "get_realsense_depth" in vlm_response_json.keys():
            if type(vlm_response_json["get_realsense_depth"]) != bool or not vlm_response_json["get_realsense_depth"]:
                vlm_message_json = {
                    "error": f"Received skill get_realsense_depth() with invalid value: {vlm_response_json['get_realsense_depth']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            image = get_realsense_depth()
            vlm_message_json = {
                "get_realsense_depth": "success"
            }
            return construct_message(json.dumps(vlm_message_json), image)
        elif "segment" in vlm_response_json.keys():
            if type(vlm_response_json["segment"]) != dict:
                vlm_message_json = {
                    "error": f"Received skill segment() with invalid object type for segment: {vlm_response_json['segment']}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            if "camera" not in vlm_response_json["segment"].keys() or "prompt" not in vlm_response_json["segment"].keys():
                vlm_message_json = {
                    "error": f"Received skill segment() without camera and prompt as keys"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            camera = vlm_response_json["segment"]["camera"]
            prompt = vlm_response_json["segment"]["prompt"]
            if camera not in ("onboard", "realsense"):
                vlm_message_json = {
                    "error": f"Received skill segment() with invalid camera option: {camera}"
                }
                return construct_message(json.dumps(vlm_message_json))
            if type(prompt) != str:
                vlm_message_json = {
                    "error": f"Received skill segment() with invalid prompt type: {prompt}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            image = get_realsense_rgb() if camera == "realsense" else get_onboard_rgb()
            segment_data = segment(image, prompt)
            
            mask_images = []
            vlm_message_json["segment"] = []
            for cur_object in segment_data:
                mask_images.append(cur_object.mask_image)
                vlm_message_json["segment"].append({
                    "id": cur_object.id,
                    "centroid": list(cur_object.centroid),
                    "area": cur_object.area,
                    "bbox": list(cur_object.bbox),
                    "score": cur_object.score
                })
                
            vlm_message = Message(role="tool", content=json.dumps(vlm_message_json), images=[construct_image(mask_image) for mask_image in mask_images])
            return vlm_message
            
        elif "get_realsense_transform_at_point" in vlm_response_json.keys():
            if type(vlm_response_json["get_realsense_transform_at_point"]) != dict:
                vlm_message_json = {
                    "error": f"Received skill get_realsense_transform_at_point() with invalid object type for get_realsense_transform_at_point: {vlm_response_json['get_realsense_transform_at_point']}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            if "x_pixel" not in vlm_response_json["get_realsense_transform_at_point"].keys() or "y_pixel" not in vlm_response_json["get_realsense_transform_at_point"].keys():
                vlm_message_json = {
                    "error": f"Received skill get_realsense_transform_at_point() without x_pixel and y_pixel as keys"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            x_pixel = vlm_response_json["get_realsense_transform_at_point"]["x_pixel"]
            y_pixel = vlm_response_json["get_realsense_transform_at_point"]["y_pixel"]
            if type(x_pixel) != int or type(y_pixel) != int:
                vlm_message_json = {
                    "error": f"Received skill get_realsense_transform_at_point() with x- or y-pixel type"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            depth_image = realsense.get_images()[1]
            transform = get_realsense_transform_at_point(depth_image, x_pixel, y_pixel)
            
            vlm_message_json = {
                "get_realsense_transform_at_point": {
                    "x": transform[0, 0],
                    "y": transform[1, 0],
                    "z": transform[2, 0]
                }
            }
            
            return construct_message(json.dumps(vlm_message_json))
        elif "forward_kinematics" in vlm_response_json.keys():
            if type(vlm_response_json["forward_kinematics"]) != bool or not vlm_response_json["forward_kinematics"]:
                vlm_message_json = {
                    "error": f"Received skill forward_kinematics() with invalid value: {vlm_response_json['forward_kinematics']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            transform = forward_kinematics_()
            
            vlm_message_json = {
                "forward_kinematics": {
                    "x": transform[0],
                    "y": transform[1],
                    "z": transform[2]
                }
            }
    
            return construct_message(json.dumps(vlm_message_json))
        elif "plan_inverse_kinematics" in vlm_response_json.keys():
            if type(vlm_response_json["plan_inverse_kinematics"]) != dict:
                vlm_message_json = {
                    "error": f"Received skill plan_inverse_kinematics() with invalid object type for plan_inverse_kinematics: {vlm_response_json['plan_inverse_kinematics']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            if "gripper_pitch_degrees" not in vlm_response_json["plan_inverse_kinematics"].keys() or "desired_translation" not in vlm_response_json["plan_inverse_kinematics"].keys():
                vlm_message_json = {
                    "error": f"Received skill plan_inverse_kinematics() without gripper_pitch_degrees and desired_translation as keys"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            
            gripper_pitch_degrees = vlm_response_json["plan_inverse_kinematics"]["gripper_pitch_degrees"]
            desired_translation = vlm_response_json["plan_inverse_kinematics"]["desired_translation"]
            if type(gripper_pitch_degrees) != int or type(desired_translation) != dict:
                vlm_message_json = {
                    "error": f"Received skill plan_inverse_kinematics() with gripper_pitch_degrees or desired_translation type"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            if "x" not in desired_translation.keys() or "y" not in desired_translation.keys() or "z" not in desired_translation.keys():
                vlm_message_json = {
                    "error": f"Received skill plan_inverse_kinematics() without x, y, and z as keys in desired_translation"
                }
                return construct_message(json.dumps(vlm_message_json))
            x = desired_translation["x"]
            y = desired_translation["y"]
            z = desired_translation["z"]
            if type(x) != float or type(y) != float or type(z) != float:
                vlm_message_json = {
                    "error": f"Received skill plan_inverse_kinematics() with invalid type for x, y, or z"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            transform = plan_inverse_kinematics(gripper_pitch_degrees, np.atleast_2d([x, y, z]).T)
            vlm_message_json = {
                "plan_inverse_kinematics": {
                    "x": transform[0],
                    "y": transform[1],
                    "z": transform[2]
                }
            }
    
            return construct_message(json.dumps(vlm_message_json))
        elif "execute_inverse_kinematics" in vlm_response_json.keys():
            if type(vlm_response_json["execute_inverse_kinematics"]) != dict:
                vlm_message_json = {
                    "error": f"Received skill execute_inverse_kinematics() with invalid object type for execute_inverse_kinematics: {vlm_response_json['execute_inverse_kinematics']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            if "gripper_pitch_degrees" not in vlm_response_json["execute_inverse_kinematics"].keys() or "desired_translation" not in vlm_response_json["execute_inverse_kinematics"].keys():
                vlm_message_json = {
                    "error": f"Received skill execute_inverse_kinematics() without gripper_pitch_degrees and desired_translation as keys"
                }
                return construct_message(json.dumps(vlm_message_json))
    
    
            gripper_pitch_degrees = vlm_response_json["execute_inverse_kinematics"]["gripper_pitch_degrees"]
            desired_translation = vlm_response_json["execute_inverse_kinematics"]["desired_translation"]
            if type(gripper_pitch_degrees) != int or type(desired_translation) != dict:
                vlm_message_json = {
                    "error": f"Received skill execute_inverse_kinematics() with gripper_pitch_degrees or desired_translation type"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            if "x" not in desired_translation.keys() or "y" not in desired_translation.keys() or "z" not in desired_translation.keys():
                vlm_message_json = {
                    "error": f"Received skill execute_inverse_kinematics() without x, y, and z as keys in desired_translation"
                }
                return construct_message(json.dumps(vlm_message_json))
            x = desired_translation["x"]
            y = desired_translation["y"]
            z = desired_translation["z"]
            if type(x) != float or type(y) != float or type(z) != float:
                vlm_message_json = {
                    "error": f"Received skill execute_inverse_kinematics() with invalid type for x, y, or z"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            transform = execute_inverse_kinematics(gripper_pitch_degrees, np.atleast_2d([x, y, z]).T)
            vlm_message_json = {
                "execute_inverse_kinematics": {
                    "x": transform[0],
                    "y": transform[1],
                    "z": transform[2]
                }
            }
    
            return construct_message(json.dumps(vlm_message_json))
        elif "close_gripper" in vlm_response_json.keys():
            if type(vlm_response_json["close_gripper"]) != bool or not vlm_response_json["close_gripper"]:
                vlm_message_json = {
                    "error": f"Received skill close_gripper() with invalid object type for close_gripper: {vlm_response_json['close_gripper']}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            res = close_gripper()
            vlm_message_json = {
                "close_gripper": res
            }
            
            return construct_message(json.dumps(vlm_message_json))
        elif "open_gripper" in vlm_response_json.keys():
            if type(vlm_response_json["open_gripper"]) != bool or not vlm_response_json["open_gripper"]:
                vlm_message_json = {
                    "error": f"Received skill open_gripper() with invalid object type for open_gripper: {vlm_response_json['open_gripper']}"
                }
                return construct_message(json.dumps(vlm_message_json))
    
            open_gripper()
            vlm_message_json = {
                "open_gripper": "success"
            }
    
            return construct_message(json.dumps(vlm_message_json))
        elif "finished" in vlm_response_json.keys():
            if type(vlm_response_json["finished"]) != str:
                vlm_message_json = {
                    "error": f"Received skill finished() with invalid object type for finished: {vlm_response_json['finished']}"
                }
                return construct_message(json.dumps(vlm_message_json))
            
            return None
        else:
            # Key not recognized
            vlm_message_json = {
                "error": f"Received unknown key in JSON"
            }
            return construct_message(json.dumps(vlm_message_json))
    except Exception as e:
        vlm_message_json = {
            "error": f"Something failed: {e}"
        }
        return construct_message(json.dumps(vlm_message_json))