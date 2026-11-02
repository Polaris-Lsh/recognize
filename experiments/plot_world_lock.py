"""Render the synthetic world-lock vs pixel-lock error chart."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--csv", type=Path, default=root / "artifacts" / "world_lock_synthetic.csv")
    parser.add_argument("--output", type=Path, default=root / "artifacts" / "world_lock_synthetic.png")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.csv.open("r", encoding="utf-8")))
    times = [float(row["t"]) for row in rows]
    world = [float(row["world_error_deg"]) for row in rows]
    pixel = [float(row["pixel_lock_error_deg"]) for row in rows]
    t_max = max(times)
    e_max = max(max(world), max(pixel), 1.0) * 1.12
    y_max = int(np.ceil(e_max / 4.0) * 4.0)

    width, height = 920, 470
    canvas = np.full((height, width, 3), (24, 27, 35), dtype=np.uint8)
    left, top, plot_w, plot_h = 78, 54, 790, 330
    right, bottom = left + plot_w, top + plot_h
    cv2.rectangle(canvas, (left, top), (right, bottom), (58, 63, 76), 1)

    # Occlusion band.
    occ_start = next((t for t, row in zip(times, rows) if row["occluded"] == "True"), 3.0)
    occ_end = next((t for t, row in reversed(list(zip(times, rows))) if row["occluded"] == "True"), 4.2)
    x0 = left + int(occ_start / t_max * plot_w)
    x1 = left + int(occ_end / t_max * plot_w)
    cv2.rectangle(canvas, (x0, top), (x1, bottom), (45, 48, 58), -1)
    cv2.putText(canvas, "occlusion", (x0 + 8, top + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 168, 182), 1)

    # Axes ticks and labels.
    for e in range(0, y_max + 1, 4):
        y = bottom - int(e / y_max * plot_h)
        cv2.line(canvas, (left - 5, y), (left, y), (110, 118, 132), 1)
        cv2.putText(canvas, str(e), (left - 28, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 158, 172), 1)
    for t in range(0, int(t_max) + 1, 2):
        x = left + int(t / t_max * plot_w)
        cv2.line(canvas, (x, bottom), (x, bottom + 5), (110, 118, 132), 1)
        cv2.putText(canvas, str(t), (x - 4, bottom + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 158, 172), 1)
    cv2.putText(canvas, "error (deg)", (14, top + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 168, 182), 1)
    cv2.putText(canvas, "time (s)", (right - 56, bottom + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 168, 182), 1)

    def points(values):
        return np.array([
            (left + int(t / t_max * plot_w), bottom - int(v / y_max * plot_h))
            for t, v in zip(times, values)
        ], dtype=np.int32)

    cv2.polylines(canvas, [points(world)], False, (110, 220, 170), 2)
    cv2.polylines(canvas, [points(pixel)], False, (80, 80, 235), 2)

    cv2.putText(canvas, "World-lock vs pixel-lock under head pan",
                (24, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 239, 246), 2)
    cv2.putText(canvas, "synthetic, 0.8 px observation noise",
                (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 158, 172), 1)
    cv2.putText(canvas, "world lock (mean 0.17 deg)", (left + 16, top + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 220, 170), 1)
    cv2.putText(canvas, "pixel lock (occluded mean 12.14 deg)", (left + 16, top + 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 80, 235), 1)
    cv2.putText(canvas, "World lock projects the belief into the current pose; pixel lock freezes in the old image.",
                (left, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 188, 200), 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), canvas)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
