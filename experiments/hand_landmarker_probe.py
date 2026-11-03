"""Quick probe: MediaPipe HandLandmarker on the built-in camera.

Not part of the production runtime; used to verify the finger-pointing stack
before the external UVC camera arrives.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
OUT = ROOT / "artifacts" / "hand_probe.png"

WIDTH, HEIGHT = 640, 480


def main() -> None:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("camera not opened")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    start = time.monotonic()
    found = 0
    last_frame = None
    last_t_ms = -1
    for index in range(90):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t_ms = max(last_t_ms + 1, int((time.monotonic() - start) * 1000))
        last_t_ms = t_ms
        result = landmarker.detect_for_video(mp_image, t_ms)
        if result.hand_landmarks:
            found += 1
            hand = result.hand_landmarks[0]
            tip = hand[8]
            mcp = hand[5]
            cv2.circle(frame, (int(tip.x * WIDTH), int(tip.y * HEIGHT)), 8, (0, 255, 0), -1)
            cv2.circle(frame, (int(mcp.x * WIDTH), int(mcp.y * HEIGHT)), 6, (0, 128, 255), -1)
            cv2.line(
                frame,
                (int(mcp.x * WIDTH), int(mcp.y * HEIGHT)),
                (int(tip.x * WIDTH), int(tip.y * HEIGHT)),
                (0, 255, 255),
                2,
            )
            if index % 10 == 0:
                print("tip", round(tip.x, 3), round(tip.y, 3), "mcp", round(mcp.x, 3), round(mcp.y, 3))
        last_frame = frame

    if last_frame is not None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT), last_frame)
    print(f"hand frames: {found}")
    print(f"wrote {OUT}")
    cap.release()
    landmarker.close()


if __name__ == "__main__":
    main()
