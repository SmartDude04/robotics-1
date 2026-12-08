import base64
import io
import os
from dataclasses import dataclass

import numpy as np
import requests

import cv2.typing
from PIL import Image
from dotenv import load_dotenv

@dataclass
class SegmentedObject:
    id: int
    centroid: tuple[int, int]
    area: float | int
    bbox: tuple[float | int, float | int, float | int, float | int]
    score: float | int
    mask_image: cv2.typing.MatLike

class Sam:
    def __init__(self):
        load_dotenv()
        self.url = f"{os.getenv("SAM_SERVER_URL")}/segment"
        
        
    def segment_image(self, image: cv2.typing.MatLike, prompt: str):
        success, encoded = cv2.imencode(".jpg", image)
        
        if not success:
            raise RuntimeError("Failed to encode image in segment_image()")
        
        response = requests.post(
            self.url,
            files={
                "file": (
                    "image.jpg",
                    encoded.tobytes(),
                    "image/jpeg"
                )
            },
            data={
                "prompt": prompt
            },
            timeout=30
        )
        
        response.raise_for_status()
        response_data = response.json()
        
        segmented_objects: list[SegmentedObject] = []
        for segmented_object in response_data["objects"]:
            # Decode the Base64-encoded PNG
            mask_bytes = base64.b64decode(segmented_object["mask_png_base64"])
            mask_image = Image.open(io.BytesIO(mask_bytes))
            mask_opencv = np.array(mask_image.convert("L"))
            mask_opencv[int(segmented_object["centroid"]["y"])][int(segmented_object["centroid"]["x"])] = 127

            segmented_objects.append(SegmentedObject(
                id=segmented_object["id"],
                centroid=(
                    segmented_object["centroid"]["x"],
                    segmented_object["centroid"]["y"]
                ),
                area=segmented_object["area"],
                bbox=segmented_object["bbox"],
                score=segmented_object["score"],
                mask_image=mask_opencv
            ))
        
        return segmented_objects