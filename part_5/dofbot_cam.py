from datetime import datetime
import os
import cv2

# To save the photos from the dofbot to your device:
#   cd <destination_folder>
#   scp "<group_x>@<dofbot_IP>:~/robotics-1/part_5/photos/*.jpg" .
#   password: <group_x>

# saves the jpg photos to "robotics-1/part_5/photos"
# Returns: string of the filepath destination of the photo taken
def photo_capture() -> str:
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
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

# deletes all jpg photos in "robotics-1/part_5/photos"
def photo_clear() -> None:
    for file_name in os.listdir("part_5/photos"):
        if file_name.endswith(".jpg"):
            os.remove(f"part_5/photos/{file_name}")
