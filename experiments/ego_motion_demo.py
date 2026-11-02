"""Synthetic demo for ego-motion compensated highlighting."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from claire.ego_motion import EgoMotionCompensator, draw_motion_overlay
from claire.geometry import CameraModel, HeadPose, homography_between_poses

WIDTH, HEIGHT = 960, 540
FPS = 30
DURATION = 4.0
CAMERA = CameraModel.from_horizontal_fov(WIDTH, HEIGHT, 100.0)


def background():
    frame = np.full((HEIGHT, WIDTH, 3), (28, 31, 39), dtype=np.uint8)
    for x in range(80, WIDTH, 120):
        cv2.line(frame, (x, 40), (x, HEIGHT - 40), (52, 57, 68), 2)
    for y in range(60, HEIGHT, 100):
        cv2.line(frame, (40, y), (WIDTH - 40, y), (52, 57, 68), 2)
    cv2.rectangle(frame, (90, 90), (270, 220), (70, 150, 120), -1)
    cv2.rectangle(frame, (360, 130), (570, 330), (75, 115, 190), -1)
    cv2.rectangle(frame, (650, 80), (850, 210), (165, 120, 70), -1)
    cv2.putText(frame, "STATIC DESK", (390, 500),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 108, 122), 2)
    return frame


def pose_at(t: float) -> HeadPose:
    return HeadPose(
        pan_deg=18.0 * math.sin(2.0 * math.pi * t / DURATION),
        tilt_deg=3.0 * math.sin(2.0 * math.pi * t / DURATION),
    )


def moving_square(t: float) -> tuple[int, int, int, int]:
    x = int(420 + 180 * math.sin(4.0 * math.pi * t / DURATION))
    y = int(300 + 45 * math.cos(2.0 * math.pi * t / DURATION))
    return x, y, x + 58, y + 58


def main():
    output_dir = Path(__file__).resolve().parents[1] / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "ego_motion_demo.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    base = background()
    compensator = EgoMotionCompensator(CAMERA, threshold=30, min_area=120)
    key_frame = None

    total = int(FPS * DURATION)
    for index in range(total):
        t = index / FPS
        pose = pose_at(t)
        homography = np.asarray(
            homography_between_poses(CAMERA, HeadPose(), pose), dtype=np.float64
        )
        frame = cv2.warpPerspective(base, homography, (WIDTH, HEIGHT))
        x0, y0, x1, y1 = moving_square(t)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (235, 235, 235), -1)

        result = compensator.process(frame, pose)
        canvas = draw_motion_overlay(frame, result)
        cv2.putText(canvas, "EGO-MOTION COMPENSATED MOTION", (24, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 239, 246), 2)
        cv2.putText(canvas,
                    f"pan {pose.pan_deg:+05.1f} deg | head rotation compensated; red = environment motion",
                    (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 175), 1)
        writer.write(canvas)
        if index == total // 2:
            key_frame = canvas.copy()

    writer.release()
    if key_frame is not None:
        cv2.imwrite(str(output_dir / "ego_motion_demo_key.png"), key_frame)
    print(f"wrote {video_path}")


if __name__ == "__main__":
    main()
