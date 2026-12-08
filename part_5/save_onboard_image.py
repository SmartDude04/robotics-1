import cv2

from part_1.dofbot_comms import Dofbot

dofbot = Dofbot()

i = 0
while input("Press Enter to take a photo, e to exit") != "e":
    img = dofbot.photo_capture()
    cv2.imwrite(f"photo{i}.png", img)
    i += 1