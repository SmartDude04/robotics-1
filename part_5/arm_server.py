import base64
import logging
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from part_1.dofbot_comms import Dofbot

logger = logging.getLogger(__name__)


class MoveJointsRequest(BaseModel):
    joint_angles: list[float | int] = Field(min_length=6, max_length=6)
    duration_milliseconds: int = Field(strict=True, ge=1, le=30_000)


class JointAnglesResponse(BaseModel):
    current_joint_angles: list[float | int]


class ImageResponse(BaseModel):
    image_base64: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.hardware_lock = threading.Lock()
    app.state.dofbot = Dofbot()
    try:
        yield
    finally:
        del app.state.dofbot


app = FastAPI(lifespan=lifespan)


def read_joint_angles(dofbot: Dofbot) -> list[float]:
    """Read and validate feedback while the caller holds the hardware lock."""
    angles = np.asarray(dofbot.get_joint_angles(), dtype=float)

    if angles.shape != (6, 1) or not np.isfinite(angles).all():
        raise RuntimeError("Robot returned invalid joint-angle feedback")

    return angles[:, 0].tolist()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "running"}


@app.post("/set_joint_angles", response_model=JointAnglesResponse)
def set_joint_angles(payload: MoveJointsRequest, request: Request) -> JointAnglesResponse:
    try:
        target_angles = np.asarray(payload.joint_angles, dtype=float).reshape(6, 1)

        with request.app.state.hardware_lock:
            dofbot = request.app.state.dofbot
            dofbot.move_joints(target_angles, payload.duration_milliseconds)
            
            current_angles = read_joint_angles(dofbot)

        return JointAnglesResponse(current_joint_angles=current_angles)
    
    except Exception as exc:
        logger.exception("Failed to move joints or read joint feedback")
        raise HTTPException(status_code=500, detail="Joint command or feedback failed; the robot may have moved.") from exc


@app.get("/get_joint_angles", response_model=JointAnglesResponse)
def get_joint_angles(request: Request) -> JointAnglesResponse:
    try:
        with request.app.state.hardware_lock:
            current_angles = read_joint_angles(request.app.state.dofbot)

        return JointAnglesResponse(current_joint_angles=current_angles)
    except Exception as exc:
        logger.exception("Failed to read joint angles")
        raise HTTPException(status_code=500, detail="Failed to read joint angles.") from exc


@app.get("/capture_image", response_model=ImageResponse)
def capture_image(request: Request) -> ImageResponse:
    try:
        with request.app.state.hardware_lock:
            frame = request.app.state.dofbot.photo_capture()

        if frame is None or frame.size == 0:
            raise RuntimeError("Camera returned an empty image")

        # Encoding does not access hardware, so release the lock first
        success, encoded_image = cv2.imencode(".jpg", frame)
        if not success:
            raise RuntimeError("Failed to encode camera image")

        return ImageResponse(image_base64=base64.b64encode(encoded_image.tobytes()).decode("utf-8"))
    except Exception as exc:
        logger.exception("Failed to capture or encode image")
        raise HTTPException(status_code=500, detail="Failed to capture image.") from exc