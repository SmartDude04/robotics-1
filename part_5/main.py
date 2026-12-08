import glob
import os
import time

import cv2
import numpy as np

from part_5.calibrate_camera import calibrate_camera
from part_5.realsense import Realsense
from part_5.sam_client import Sam
from part_5.vlm import construct_message
from vlm import Vlm

calibrate_camera([cv2.imread(filename) for filename in glob.glob("part_5/realsense_calibration_images/*.jpg")], (9, 6))
exit(0)
vlm = Vlm()
realsense = Realsense()
time.sleep(1)
sam = Sam()

rgb, depth = realsense.get_images()
cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)
cv2.imshow("RealSense", rgb)
cv2.waitKey(1)
res = sam.segment_image(rgb, "Box")

for obj in res:
    cv2.imshow('RealSense', np.hstack((rgb, cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET), cv2.applyColorMap(cv2.convertScaleAbs(obj.mask_image, alpha=0.03), cv2.COLORMAP_JET))))
    cv2.waitKey(1)
    print(obj)
    print(f"Depth: {realsense.depth_at_point(depth, int(obj.centroid[0]), int(obj.centroid[1]))}")
    print(vlm.chat(construct_message("What is on the top of the block?", image=rgb)))
    
    