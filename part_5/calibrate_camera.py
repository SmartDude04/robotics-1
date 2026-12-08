import cv2
import cv2.typing
import numpy as np


def calibrate_camera(images: list[cv2.typing.MatLike], checkerboard_size: tuple[int, int]) -> tuple[float, cv2.typing.MatLike, cv2.typing.MatLike]:
    """
    From a set of images with a checkerboard, returns the intrinsic camera matrix and distortion coefficients
    
    :param images: List of images to calibrate from
    :param checkerboard_size: Size of the vertices in the calibration checkerboard
    :return: A tuple containing the residuals, intrinsic camera matrix, and distortion coefficients, in that order
    """
    
    if len(images) < 1:
        raise ValueError("images should have size >= 1")
    
    # Termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
    objp[:,:2] = np.mgrid[0:checkerboard_size[0],0:checkerboard_size[1]].T.reshape(-1,2)
    
    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
        
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
        # Find the chess board corners
        ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)

        
        # If found, add object points, image points (after refining them)
        if ret:
            objpoints.append(objp)
    
            corners2 = cv2.cornerSubPix(gray,corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)
            
            cv2.drawChessboardCorners(image, (checkerboard_size[0],checkerboard_size[1]), corners2, ret)
            cv2.imshow('img', image)
            cv2.waitKey(500)
        else:
            cv2.imshow('img', image)
            cv2.waitKey(500)
    
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    return ret, mtx, dist