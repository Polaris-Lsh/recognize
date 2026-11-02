"""Synthetic world-lock vs pixel-lock experiment.

A stationary object is placed in world angles. The head pans, a noisy pixel
observation is produced from the true projection, and two memories are
compared:

- world lock: pixel -> world angles -> belief -> project back
- pixel lock: remember the last observed pixel

The point is not a leaderboard. The point is to isolate whether world memory
actually removes self-motion from a stationary object.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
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


def world_error(angles, truth) -> float:
    return math.hypot(angles[0] - truth[0], angles[1] - truth[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "world_lock_synthetic.csv",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    camera = CameraModel.from_horizontal_fov(WIDTH, HEIGHT, HFOV)
    lock = WorldLock(camera)
    rows = []
    world_errors = []
    pixel_errors = []
    occluded_world_errors = []
    occluded_pixel_errors = []

    total = int(FPS * DURATION)
    for index in range(total):
        t = index / FPS
        pose = pose_at(t)
        true_pixel = camera.world_angles_to_pixel(TRUE_ANGLES, pose)
        if true_pixel is None:
            continue

        occluded = OCCLUSION_START <= t <= OCCLUSION_END
        noisy_pixel = None
        if not occluded:
            noisy_pixel = (
                true_pixel[0] + rng.gauss(0.0, 0.8),
                true_pixel[1] + rng.gauss(0.0, 0.8),
            )

        snapshot = lock.observe_pixel(noisy_pixel, pose, t)
        if snapshot is None:
            continue

        world_err = world_error((snapshot.azimuth, snapshot.elevation), TRUE_ANGLES)
        pixel_pixel = lock.pixel_lock.snapshot()
        pixel_world = (
            camera.pixel_to_world_angles(pixel_pixel, pose)
            if pixel_pixel is not None
            else (0.0, 0.0)
        )
        pixel_err = world_error(pixel_world, TRUE_ANGLES)
        world_errors.append(world_err)
        pixel_errors.append(pixel_err)
        if occluded:
            occluded_world_errors.append(world_err)
            occluded_pixel_errors.append(pixel_err)

        rows.append({
            "t": round(t, 4),
            "phase": "occluded" if occluded else "visible",
            "pan_deg": round(pose.pan_deg, 3),
            "tilt_deg": round(pose.tilt_deg, 3),
            "occluded": occluded,
            "true_az": TRUE_ANGLES[0],
            "true_el": TRUE_ANGLES[1],
            "world_az": round(snapshot.azimuth, 4),
            "world_el": round(snapshot.elevation, 4),
            "world_error_deg": round(world_err, 4),
            "pixel_lock_az": round(pixel_world[0], 4),
            "pixel_lock_el": round(pixel_world[1], 4),
            "pixel_lock_error_deg": round(pixel_err, 4),
            "confidence": round(snapshot.confidence, 4),
            "uncertainty_deg": round(snapshot.uncertainty_deg, 4),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    mean_world = sum(world_errors) / max(1, len(world_errors))
    mean_pixel = sum(pixel_errors) / max(1, len(pixel_errors))
    mean_occ_world = sum(occluded_world_errors) / max(1, len(occluded_world_errors))
    mean_occ_pixel = sum(occluded_pixel_errors) / max(1, len(occluded_pixel_errors))
    print(f"frames: {len(rows)}")
    print(f"all frames  world {mean_world:.3f} deg | pixel {mean_pixel:.3f} deg")
    print(f"occluded    world {mean_occ_world:.3f} deg | pixel {mean_occ_pixel:.3f} deg")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
