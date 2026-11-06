"""Collect (frame_t, action, frame_t+1) pairs from the real two-axis head.

Usage:
  PYTHONPATH=. .venv/Scripts/python.exe -m experiments.collect_pairs \
      --port COM4 --camera 1 --pairs 50

Requires:
  - firmware/claire_head flashed; serial at 115200
  - MF200 UVC camera (index 1 on this machine)
  - 5V servo supply, common ground
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import cv2

from devices.head_client import HeadClient, HeadStatus

ROOT = Path(__file__).resolve().parents[1]
PAN_VALUES = (-40.0, 0.0, 40.0)
TILT_VALUES = (-20.0, 0.0, 20.0)


def wait_for_pose(head: HeadClient, pan: float, tilt: float, timeout: float = 3.0) -> HeadStatus:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        status = head.read_latest()
        if status is not None:
            last = status
            if abs(status.pan - pan) < 1.2 and abs(status.tilt - tilt) < 1.2:
                return status
        time.sleep(0.03)
    if last is None:
        raise RuntimeError("no status from head; is firmware flashed and port correct?")
    raise RuntimeError(f"pose not reached: target=({pan:.1f},{tilt:.1f}) last={last}")


def make_poses(count: int, pan_only: bool = False) -> list[tuple[float, float]]:
    if pan_only:
        grid = [(p, 0.0) for p in PAN_VALUES]
    else:
        grid = [(p, t) for p in PAN_VALUES for t in TILT_VALUES]
    poses: list[tuple[float, float]] = [(0.0, 0.0)]
    rng = random.Random(7)
    while len(poses) < count:
        if len(poses) % len(grid) == 1:
            batch = grid[:]
            rng.shuffle(batch)
        poses.append(batch[(len(poses) - 1) % len(grid)])
    return poses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--settle", type=float, default=0.5)
    parser.add_argument("--pan-only", action="store_true", help="keep tilt at 0; pan-only pilot")
    parser.add_argument("--out", default=str(ROOT / "data" / "hardware"))
    args = parser.parse_args()

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not opened")

    # Warm up exposure/white balance and drop buffered frames.
    for _ in range(15):
        cap.read()

    poses = make_poses(args.pairs + 1, pan_only=args.pan_only)
    rows: list[dict] = []

    with HeadClient(args.port) as head:
        for index, (pan, tilt) in enumerate(poses):
            head.send_pose(pan, tilt)
            status = wait_for_pose(head, pan, tilt)
            time.sleep(args.settle)
            # Re-read after settle so the recorded angle is the settled one.
            settled = head.read_latest() or status
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"camera read failed at frame {index}")
            name = f"{index:06d}.jpg"
            cv2.imwrite(str(frames_dir / name), frame)
            rows.append(
                {
                    "frame_id": index,
                    "timestamp_ms": settled.timestamp_ms,
                    "pan": f"{settled.pan:.3f}",
                    "tilt": f"{settled.tilt:.3f}",
                    "target_pan": f"{pan:.3f}",
                    "target_tilt": f"{tilt:.3f}",
                    "file": f"frames/{name}",
                }
            )
            print(f"{index + 1}/{len(poses)} pan={settled.pan:+.2f} tilt={settled.tilt:+.2f} -> {name}")

    cap.release()

    index_path = out / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    pairs_path = out / "pairs.csv"
    with pairs_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "frame_t",
                "frame_t1",
                "pan_t",
                "tilt_t",
                "pan_t1",
                "tilt_t1",
                "dpan",
                "dtilt",
            ],
        )
        writer.writeheader()
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            writer.writerow(
                {
                    "pair_id": i,
                    "frame_t": a["file"],
                    "frame_t1": b["file"],
                    "pan_t": a["pan"],
                    "tilt_t": a["tilt"],
                    "pan_t1": b["pan"],
                    "tilt_t1": b["tilt"],
                    "dpan": f"{float(b['pan']) - float(a['pan']):.3f}",
                    "dtilt": f"{float(b['tilt']) - float(a['tilt']):.3f}",
                }
            )

    print(f"wrote {index_path}")
    print(f"wrote {pairs_path}")
    print(f"frames: {len(rows)}; pairs: {len(rows) - 1}")


if __name__ == "__main__":
    main()
