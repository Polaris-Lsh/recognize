"""Real-time ego-motion highlighted view.

With a head connected: use servo pose to compensate self-motion.
Without a head: pose stays at zero, so real camera motion is highlighted.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from claire.ego_motion import EgoMotionCompensator, draw_motion_overlay
from claire.geometry import CameraModel, HeadPose
from claire.recording import SessionRecorder


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hfov", type=float, default=70.0)
    parser.add_argument("--head-port", type=str, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument(
        "--session-root",
        type=Path,
        default=root / "artifacts" / "sessions",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not capture.isOpened():
        raise RuntimeError("camera could not be opened")

    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        raise RuntimeError("camera frame could not be read")
    height, width = first_frame.shape[:2]
    camera = CameraModel.from_horizontal_fov(width, height, args.hfov)
    compensator = EgoMotionCompensator(camera, threshold=26, min_area=140)

    head = None
    if args.head_port:
        from devices.head_client import HeadClient

        head = HeadClient(args.head_port)
        try:
            head.connect()
            print(f"head connected: {args.head_port}")
        except Exception as error:
            print(f"head unavailable, continuing with zero pose: {error}")
            head = None

    recorder = None
    if args.record:
        recorder = SessionRecorder(
            args.session_root,
            metadata={
                "camera_index": args.camera,
                "width": width,
                "height": height,
                "hfov_deg": args.hfov,
                "head_port": args.head_port,
                "mode": "ego_motion",
            },
        )
        recorder.event("session_start", mode="ego_motion")

    pose = HeadPose()
    frame_count = 0
    started = time.perf_counter()
    rows = []
    print("Ego view: environment motion is highlighted; q=quit, r=reset")

    try:
        frame = first_frame
        while True:
            frame_count += 1
            now = time.perf_counter()
            if frame_count > 1:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("camera frame could not be read")

            if head is not None:
                status = head.read_latest()
                if status is not None:
                    pose = HeadPose(pan_deg=status.pan, tilt_deg=status.tilt)

            result = compensator.process(frame, pose)
            canvas = draw_motion_overlay(frame, result)
            cv2.putText(canvas, "EGO-MOTION VIEW", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 239, 246), 2)
            cv2.putText(
                canvas,
                f"pan {pose.pan_deg:+05.1f} tilt {pose.tilt_deg:+04.1f} | "
                f"residual {result.residual_mean:.1f} | "
                f"env regions {len(result.regions)}",
                (16, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (150, 160, 175),
                1,
            )

            frame_record = {
                "frame": frame_count,
                "elapsed": now - started,
                "pose": [pose.pan_deg, pose.tilt_deg],
                "residual_mean": result.residual_mean,
                "valid_ratio": result.valid_ratio,
                "motion_regions": [
                    {"bbox": list(region.bbox), "area": region.area}
                    for region in result.regions
                ],
            }
            rows.append(frame_record)
            if recorder is not None:
                recorder.frame(frame_record)

            if not args.no_display:
                cv2.imshow("Claire / ego motion", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    compensator.reset()
                    if recorder is not None:
                        recorder.event("ego_reset")

            if args.max_frames and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if head is not None:
            head.close()
        if recorder is not None:
            recorder.event("session_stop", processed_frames=frame_count)
            session_dir = recorder.close({"processed_frames": frame_count})
            print(f"wrote session {session_dir}")
        print(f"processed {frame_count} frames")


if __name__ == "__main__":
    main()
