"""Pose bias/latency observability experiment.

A constant pose error cancels when the same wrong pose is used both to
convert the observation into world coordinates and to project the belief
back into the image. The overlay can therefore look perfect while the
world-coordinate belief is biased. This experiment quantifies that trap.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from claire.geometry import CameraModel, HeadPose
from claire.world_lock import WorldLock

WIDTH, HEIGHT = 640, 480
HFOV = 100.0
FPS = 30
DURATION = 8.0
OCCLUSION_START = 3.0
OCCLUSION_END = 4.2
TRUE_ANGLES = (12.0, -4.0)


def pose_at(t: float) -> HeadPose:
    return HeadPose(
        pan_deg=28.0 * math.sin(2.0 * math.pi * t / DURATION),
        tilt_deg=5.0 * math.sin(2.0 * math.pi * t / DURATION),
    )


def run_condition(camera, bias_deg: float, delay_s: float):
    lock = WorldLock(camera)
    visible_px = []
    occluded_px = []
    world_deg = []

    for index in range(int(FPS * DURATION)):
        t = index / FPS
        true_pose = pose_at(t)
        estimated_pose = pose_at(max(0.0, t - delay_s))
        if bias_deg:
            estimated_pose = HeadPose(
                pan_deg=estimated_pose.pan_deg + bias_deg,
                tilt_deg=estimated_pose.tilt_deg,
            )

        true_pixel = camera.world_angles_to_pixel(TRUE_ANGLES, true_pose)
        if true_pixel is None:
            continue
        occluded = OCCLUSION_START <= t <= OCCLUSION_END
        snapshot = lock.observe_pixel(
            None if occluded else true_pixel,
            estimated_pose,
            t,
        )
        if snapshot is None or snapshot.pixel is None:
            continue

        pixel_error = math.hypot(
            snapshot.pixel[0] - true_pixel[0],
            snapshot.pixel[1] - true_pixel[1],
        )
        world_error = math.hypot(
            snapshot.azimuth - TRUE_ANGLES[0],
            snapshot.elevation - TRUE_ANGLES[1],
        )
        (occluded_px if occluded else visible_px).append(pixel_error)
        world_deg.append(world_error)

    def mean(values):
        return sum(values) / max(1, len(values))

    return mean(visible_px), mean(occluded_px), mean(world_deg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "pose_error_synthetic.csv",
    )
    args = parser.parse_args()

    camera = CameraModel.from_horizontal_fov(WIDTH, HEIGHT, HFOV)
    rows = []
    for bias in (-2.0, -1.0, 0.0, 1.0, 2.0):
        visible, occluded, world = run_condition(camera, bias, 0.0)
        rows.append({
            "kind": "bias",
            "bias_deg": bias,
            "delay_ms": 0,
            "visible_overlay_px": round(visible, 3),
            "occluded_overlay_px": round(occluded, 3),
            "world_error_deg": round(world, 3),
        })
    for delay_ms in (0, 33, 66, 100):
        visible, occluded, world = run_condition(camera, 0.0, delay_ms / 1000.0)
        rows.append({
            "kind": "delay",
            "bias_deg": 0.0,
            "delay_ms": delay_ms,
            "visible_overlay_px": round(visible, 3),
            "occluded_overlay_px": round(occluded, 3),
            "world_error_deg": round(world, 3),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("kind   bias  delay   visible_px  occluded_px  world_deg")
    for row in rows:
        print(
            f"{row['kind']:6s} {row['bias_deg']:5.1f} {row['delay_ms']:4d}   "
            f"{row['visible_overlay_px']:9.2f} {row['occluded_overlay_px']:11.2f} "
            f"{row['world_error_deg']:9.2f}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
