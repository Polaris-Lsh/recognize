"""AR-style overlay: beliefs drawn directly on the live frame.

The video is a see-through backdrop; every marker (dashed ghost, confidence
arc, fading prediction dots, surprise pulse) comes from BeliefWorld state,
never from replaying pixels. Swap the backdrop for an AR headset later and
the semantic layer stays identical.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import cv2
import numpy as np

from .belief import BeliefSnapshot

TEXT = (235, 240, 247)
MUTED = (150, 160, 175)
SEEN = (110, 220, 170)       # teal   - observed right now
MEMORY = (70, 150, 245)      # orange - believed but occluded
ALERT = (70, 70, 240)        # red    - prediction violated
TRACK = (200, 200, 200)

MODE_LABELS = {
    "hold": "MODE 0  HOLD LAST OBSERVATION",
    "constant_velocity": "MODE 1  CONSTANT VELOCITY",
    "adaptive": "MODE 2  ONLINE ADAPTIVE",
}


def _dashed_circle(img, center, radius, color, thickness=2):
    for start in range(0, 360, 30):
        cv2.ellipse(img, center, (radius, radius), 0, start, start + 16, color, thickness)


class OverlayRenderer:
    """Single-view overlay; the frame is the world, the markers are the mind."""

    def __init__(self, dark_alpha: float = 0.84) -> None:
        self.dark_alpha = dark_alpha
        self.history: deque[tuple[float, float]] = deque(maxlen=200)

    def render(
        self,
        frame: np.ndarray,
        snapshots: Iterable[BeliefSnapshot],
        mode: str,
        fps: float,
    ) -> np.ndarray:
        canvas = cv2.convertScaleAbs(frame, alpha=self.dark_alpha, beta=-12)
        height, width = canvas.shape[:2]
        snapshots = list(snapshots)

        surprise_now = 0.0
        for snapshot in snapshots:
            self._draw_object(canvas, snapshot, width, height)
            surprise_now = max(surprise_now, snapshot.surprise)
        self.history.append((surprise_now, fps))

        self._draw_status_bar(canvas, mode, fps, width)
        self._draw_legend(canvas, width)
        self._draw_metrics(canvas, snapshots, width, height)
        return canvas

    def _draw_object(self, canvas, snapshot: BeliefSnapshot, width, height):
        cx = int(snapshot.x * width)
        cy = int(snapshot.y * height)
        color = SEEN if snapshot.visible else MEMORY

        uncertainty_r = max(14, int(snapshot.uncertainty * width))
        _dashed_circle(canvas, (cx, cy), uncertainty_r, TRACK, 1)

        conf_r = uncertainty_r - 6
        if conf_r > 6 and snapshot.confidence > 0.03:
            cv2.ellipse(
                canvas, (cx, cy), (conf_r, conf_r), 0,
                -90, -90 + int(360 * snapshot.confidence), color, 2,
            )

        if snapshot.visible:
            cv2.circle(canvas, (cx, cy), 9, color, 2)
            cv2.circle(canvas, (cx, cy), 2, color, -1)
        else:
            _dashed_circle(canvas, (cx, cy), 10, color, 2)

        if snapshot.prediction_weight > 0.0:
            for index in range(1, 7):
                future = snapshot.position_after(index * 0.22)
                fx = int(future[0] * width)
                fy = int(future[1] * height)
                if 0 <= fx < width and 0 <= fy < height:
                    fade = 1.0 - index / 7.0
                    dot_color = tuple(int(c * fade) for c in color)
                    cv2.circle(canvas, (fx, fy), max(2, 6 - index // 2), dot_color, 1)

        if snapshot.surprise > 0.45:
            pulse = 12 + int(snapshot.surprise * 16)
            cv2.circle(canvas, (cx, cy), pulse, ALERT, 2)

    def _draw_status_bar(self, canvas, mode, fps, width):
        label = MODE_LABELS.get(mode, mode)
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (0, 0), (tw + 24, 26), (20, 22, 28), -1)
        cv2.putText(canvas, label, (12, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT, 1)
        fps_text = f"{fps:4.1f} FPS"
        (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(canvas, fps_text, (width - fw - 12, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1)

    def _draw_legend(self, canvas, width):
        entries = [
            (SEEN, "solid ring   SEEN"),
            (MEMORY, "dashed ring  REMEMBERED (occluded)"),
            (TRACK, "fading dots  PREDICTED PATH"),
            (ALERT, "red pulse    SURPRISE"),
        ]
        row_h = 17
        box_w = 236
        top = 34
        cv2.rectangle(canvas, (width - box_w - 10, top),
                      (width - 10, top + row_h * len(entries) + 10), (20, 22, 28), -1)
        for index, (color, text) in enumerate(entries):
            y = top + 14 + index * row_h
            cv2.circle(canvas, (width - box_w + 4, y - 4), 4, color, 1)
            cv2.putText(canvas, text, (width - box_w + 16, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED, 1)

    def _draw_metrics(self, canvas, snapshots, width, height):
        if snapshots:
            snapshot = snapshots[0]
            lines = (
                f"conf {snapshot.confidence:.2f}   unc {snapshot.uncertainty:.3f}   "
                f"surprise {snapshot.surprise:.2f}   w {snapshot.prediction_weight:.2f}",
            )
        else:
            lines = ("waiting for target",)

        chart_w, chart_h = 220, 30
        x0, y0 = 12, height - chart_h - 30
        cv2.rectangle(canvas, (x0, y0), (x0 + chart_w, y0 + chart_h), (40, 44, 52), 1)
        if len(self.history) >= 1:
            points = []
            for index, (surprise, _) in enumerate(self.history):
                px = x0 + int(index * chart_w / max(1, len(self.history) - 1))
                py = y0 + chart_h - int(surprise * (chart_h - 4)) - 2
                points.append((px, py))
            if len(points) == 1:
                cv2.circle(canvas, points[0], 2, ALERT, -1)
            else:
                cv2.polylines(canvas, [np.array(points, np.int32)], False, ALERT, 1)
        cv2.putText(canvas, "SURPRISE  (time)", (x0 + 4, y0 + chart_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED, 1)

        for index, line in enumerate(lines):
            cv2.putText(canvas, line, (x0 + chart_w + 16, y0 + 12 + index * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT, 1)

        cv2.putText(canvas, "0/1/2 mode    R reset    Q quit",
                    (width - 190, height - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, MUTED, 1)
