import base64
import io
import os
from typing import Literal

import cv2.typing
import numpy as np
import requests
from PIL import Image
from dotenv import load_dotenv


class ArmClient:
    def __init__(self):
        load_dotenv()
        self.url = f"{os.getenv("ARM_SERVER_URL")}"


    def get_joint_angles(self) -> np.ndarray:
        response = requests.get(
            f"{self.url}/get_joint_angles",
            timeout=30
        )

        response.raise_for_status()
        response_data = response.json()

        return np.atleast_2d(response_data["current_joint_angles"]).T
    
    def set_joint_angles(self, joint_angles: list[float | int], duration_milliseconds: int) -> np.ndarray:
        response = requests.post(
            f"{self.url}/set_joint_angles",
            json={
                "joint_angles": joint_angles,
                "duration_milliseconds": duration_milliseconds
            },
            timeout=30
        )

        response.raise_for_status()
        response_data = response.json()

        return np.atleast_2d(response_data["current_joint_angles"]).T
    
    def capture_image(self) -> cv2.typing.MatLike:
        response = requests.get(
            f"{self.url}/capture_image",
            timeout=30
        )
        
        response.raise_for_status()
        response_data = response.json()

        image_bytes = base64.b64decode(response_data["image_base64"])
        image = Image.open(io.BytesIO(image_bytes))
        opencv_image = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        
        return opencv_image
    
    def close_gripper(self) -> Literal["contact_detected", "fully_closed", "timeout"]:
        response = requests.post(
            f"{self.url}/close_gripper",
            timeout=30,
            params={
                "closed_angle": 170
            }
        )

        response.raise_for_status()
        response_data = response.json()

        return response_data["status"]
    
    def open_gripper(self) -> np.ndarray:
        response = requests.get(
            f"{self.url}/open_gripper",
            timeout=30
        )

        response.raise_for_status()
        response_data = response.json()

        return np.atleast_2d(response_data["current_joint_angles"]).T