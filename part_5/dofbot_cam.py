from datetime import datetime
import os
import cv2

# To save the photos on your device:
#   cd <destination_folder>
#   scp "group1@192.168.1.23:~/robotics-1/part_5/photos/*.jpg" .

def photo_capture() -> str:
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("ERROR: Could not open the camera")

    success, frame = camera.read()
    camera.release()
    if not success:
        raise RuntimeError("ERROR: Could not read a frame from the camera")

    photo_path = f"part_5/photos/photo_{datetime.now().strftime('%d_%H%M%S_%f')}.jpg"
    if not cv2.imwrite(photo_path, frame):
        raise RuntimeError(f"ERROR: Could not save photo to {photo_path}")

    return photo_path

def photo_clear() -> None:
    for file_name in os.listdir("part_5/photos"):
        if file_name.endswith(".jpg"):
            os.remove(f"part_5/photos/{file_name}")