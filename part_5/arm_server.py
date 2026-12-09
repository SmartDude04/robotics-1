import base64
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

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

class CloseGripperResponse(BaseModel):
    status: Literal["contact_detected", "fully_closed", "timeout"]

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
        raise RuntimeError(f"Robot returned invalid joint-angle feedback: {angles}")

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

@app.get("/open_gripper", response_model=JointAnglesResponse)
def open_gripper(request: Request) -> JointAnglesResponse:
    try:
        with request.app.state.hardware_lock:
            dofbot = request.app.state.dofbot
            dofbot.move_joint(5, 90, 1000)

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

@app.post("/close_gripper", response_model=CloseGripperResponse)
def close_gripper(request: Request, closed_angle: float | int) -> CloseGripperResponse:
    import time

    if not np.isfinite(closed_angle) or not 0 <= closed_angle <= 180:
        raise HTTPException(status_code=422, detail="closed_angle must be a finite angle between 0 and 180 degrees.")

    step_degrees = 3.0
    position_tolerance = 1.0
    movement_tolerance = 0.5
    max_stalled_steps = 3
    max_steps = 65
    timeout_seconds = 15.0
    duration_milliseconds = 150

    try:
        with request.app.state.hardware_lock:
            dofbot = request.app.state.dofbot
            deadline = time.monotonic() + timeout_seconds
            current_angle = read_joint_angles(dofbot)[5]
            stalled_steps = 0

            for _ in range(max_steps):
                if current_angle >= closed_angle - position_tolerance:
                    return CloseGripperResponse(status="fully_closed")

                if time.monotonic() >= deadline:
                    return CloseGripperResponse(status="timeout")

                target_angle = min(current_angle + step_degrees, closed_angle)
                dofbot.move_joint(5, target_angle, duration_milliseconds)
                new_angle = read_joint_angles(dofbot)[5]

                if new_angle >= closed_angle - position_tolerance:
                    return CloseGripperResponse(status="fully_closed")

                if time.monotonic() >= deadline:
                    return CloseGripperResponse(status="timeout")

                progress = new_angle - current_angle
                if progress < movement_tolerance:
                    stalled_steps += 1
                else:
                    stalled_steps = 0

                current_angle = new_angle
                if stalled_steps >= max_stalled_steps:
                    return CloseGripperResponse(status="contact_detected")

            return CloseGripperResponse(status="timeout")

    except Exception as exc:
        logger.exception("Failed to close gripper")
        raise HTTPException(status_code=500,detail="Gripper command or feedback failed; the gripper may have moved.") from exc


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