"""Synthetic moving-head demo: world lock vs naive pixel lock.

No camera or hardware required. Produces an MP4 and three key frames.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from claire.geometry import CameraModel, HeadPose

WIDTH, HEIGHT = 960, 540
FPS = 30
DURATION = 4.0
CAMERA = CameraModel.from_horizontal_fov(WIDTH, HEIGHT, 100.0)
TRUE_OBJECT = (12.0, -3.0)
PIXEL_LOCK = CAMERA.world_angles_to_pixel(TRUE_OBJECT, HeadPose())
COLORS = {
    "bg": (20, 22, 28),
    "grid": (44, 48, 58),
    "object": (80, 210, 170),
    "world": (80, 210, 170),
    "pixel": (80, 80, 235),
    "text": (235, 239, 246),
    "muted": (145, 155, 170),
}


def draw_grid(canvas, pose: HeadPose):
    for az in range(-60, 61, 10):
        top = CAMERA.world_angles_to_pixel((az, 22.0), pose)
        bottom = CAMERA.world_angles_to_pixel((az, -22.0), pose)
        if top and bottom:
            cv2.line(canvas, tuple(map(int, top)), tuple(map(int, bottom)),
                     COLORS["grid"], 1)
    for el in range(-20, 21, 10):
        left = CAMERA.world_angles_to_pixel((-55.0, el), pose)
        right = CAMERA.world_angles_to_pixel((55.0, el), pose)
        if left and right:
            cv2.line(canvas, tuple(map(int, left)), tuple(map(int, right)),
                     COLORS["grid"], 1)


def draw_marker(canvas, pixel, color, label, dashed=False, label_dx=22, label_dy=-10):
    if pixel is None:
        return
    x, y = int(pixel[0]), int(pixel[1])
    if dashed:
        for start in range(0, 360, 30):
            cv2.ellipse(canvas, (x, y), (15, 15), 0, start, start + 16, color, 2)
    else:
        cv2.circle(canvas, (x, y), 15, color, 2)
        cv2.circle(canvas, (x, y), 3, color, -1)
    if label:
        cv2.putText(canvas, label, (x + label_dx, y + label_dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def render_frame(pose: HeadPose, t: float):
    canvas = np.full((HEIGHT, WIDTH, 3), COLORS["bg"], dtype=np.uint8)
    draw_grid(canvas, pose)

    object_pixel = CAMERA.world_angles_to_pixel(TRUE_OBJECT, pose)
    draw_marker(canvas, object_pixel, COLORS["object"], "", dashed=False)
    draw_marker(canvas, object_pixel, COLORS["world"], "WORLD LOCK",
                dashed=True, label_dx=22, label_dy=-18)
    draw_marker(canvas, PIXEL_LOCK, COLORS["pixel"], "PIXEL LOCK",
                dashed=True, label_dx=22, label_dy=24)

    if object_pixel and PIXEL_LOCK:
        cv2.line(canvas, tuple(map(int, PIXEL_LOCK)), tuple(map(int, object_pixel)),
                 COLORS["pixel"], 1)

    cv2.putText(canvas, "CLAIRE / SELF-MOTION DEMO", (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, COLORS["text"], 2)
    cv2.putText(canvas, f"pan {pose.pan_deg:+05.1f} deg   tilt {pose.tilt_deg:+04.1f} deg",
                (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLORS["muted"], 1)
    cv2.putText(canvas, "static object in world: world lock stays; pixel lock drifts",
                (24, HEIGHT - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLORS["muted"], 1)
    return canvas


def main():
    output_dir = Path(__file__).resolve().parents[1] / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "head_motion_demo.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    total = int(FPS * DURATION)
    key_frames = {}
    for index in range(total):
        t = index / FPS
        pose = HeadPose(
            pan_deg=25.0 * math.sin(2.0 * math.pi * t / DURATION),
            tilt_deg=5.0 * math.sin(2.0 * math.pi * t / DURATION),
        )
        frame = render_frame(pose, t)
        writer.write(frame)
        for pan_key in (-25, 0, 25):
            if abs(pose.pan_deg - pan_key) < 0.8 and pan_key not in key_frames:
                key_frames[pan_key] = frame.copy()
    writer.release()

    for pan_key, frame in key_frames.items():
        cv2.imwrite(str(output_dir / f"head_motion_pan_{pan_key:+d}.png"), frame)
    print(f"wrote {video_path}")
    print("key frames:", sorted(key_frames))


if __name__ == "__main__":
    main()
