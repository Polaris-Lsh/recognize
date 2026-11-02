"""Ego-motion compensated motion highlighting.

A pure head rotation should make the static world cancel after warping the
previous frame. Remaining residual motion is treated as an environment event.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CameraModel, HeadPose, homography_between_poses


@dataclass(frozen=True)
class MotionRegion:
    bbox: tuple[int, int, int, int]
    area: float
    score: float


@dataclass(frozen=True)
class MotionResult:
    mask: np.ndarray
    regions: tuple[MotionRegion, ...]
    residual_mean: float
    valid_ratio: float


class EgoMotionCompensator:
    def __init__(
        self,
        camera: CameraModel,
        threshold: int = 28,
        min_area: float = 160.0,
        blur: int = 5,
        close_kernel: int = 9,
        merge_gap: float = 64.0,
    ) -> None:
        self.camera = camera
        self.threshold = threshold
        self.min_area = min_area
        self.blur = blur
        self.merge_gap = merge_gap
        self._previous_gray = None
        self._previous_pose = None
        self._kernel = np.ones((3, 3), np.uint8)
        self._close_kernel = np.ones((close_kernel, close_kernel), np.uint8)

    def reset(self) -> None:
        self._previous_gray = None
        self._previous_pose = None

    def process(self, frame: np.ndarray, pose: HeadPose) -> MotionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)
        height, width = gray.shape

        if self._previous_gray is None or self._previous_pose is None:
            self._previous_gray = gray
            self._previous_pose = pose
            return MotionResult(
                mask=np.zeros_like(gray),
                regions=(),
                residual_mean=0.0,
                valid_ratio=1.0,
            )

        homography = np.asarray(
            homography_between_poses(self.camera, self._previous_pose, pose),
            dtype=np.float64,
        )
        aligned_previous = cv2.warpPerspective(
            self._previous_gray, homography, (width, height)
        )
        valid = cv2.warpPerspective(
            np.full_like(gray, 255), homography, (width, height)
        )
        valid = cv2.threshold(valid, 200, 255, cv2.THRESH_BINARY)[1]

        current_f = aligned_previous.astype(np.float32)
        previous_f = gray.astype(np.float32)
        previous_mean, previous_std = cv2.meanStdDev(
            previous_f, mask=valid
        )
        aligned_mean, aligned_std = cv2.meanStdDev(
            current_f, mask=valid
        )
        scale = float(previous_std[0, 0] / max(aligned_std[0, 0], 1.0))
        offset = float(previous_mean[0, 0] - aligned_mean[0, 0] * scale)
        aligned_previous = cv2.convertScaleAbs(
            aligned_previous, alpha=scale, beta=offset
        )

        difference = cv2.absdiff(gray, aligned_previous)
        difference[valid == 0] = 0
        mask = cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append([
                float(x), float(y), float(x + w), float(y + h),
                area, float(difference[y:y + h, x:x + w].mean()),
            ])

        merged = []
        for box in sorted(boxes, key=lambda item: item[4], reverse=True):
            joined = False
            for group in merged:
                if not (
                    box[0] > group[2] + self.merge_gap
                    or box[2] < group[0] - self.merge_gap
                    or box[1] > group[3] + self.merge_gap
                    or box[3] < group[1] - self.merge_gap
                ):
                    total_area = group[4] + box[4]
                    group[5] = (group[5] * group[4] + box[5] * box[4]) / max(total_area, 1.0)
                    group[0] = min(group[0], box[0])
                    group[1] = min(group[1], box[1])
                    group[2] = max(group[2], box[2])
                    group[3] = max(group[3], box[3])
                    group[4] = total_area
                    joined = True
                    break
            if not joined:
                merged.append(box.copy())

        regions = [
            MotionRegion(
                bbox=(int(g[0]), int(g[1]), int(g[2] - g[0]), int(g[3] - g[1])),
                area=g[4],
                score=g[5],
            )
            for g in merged
        ]
        regions.sort(key=lambda region: region.area, reverse=True)

        valid_ratio = float(np.count_nonzero(valid) / valid.size)
        residual_mean = float(difference[valid > 0].mean()) if valid_ratio else 0.0

        self._previous_gray = gray
        self._previous_pose = pose
        return MotionResult(
            mask=mask,
            regions=tuple(regions[:5]),
            residual_mean=residual_mean,
            valid_ratio=valid_ratio,
        )


def draw_motion_overlay(
    frame: np.ndarray,
    result: MotionResult,
    highlight=(70, 70, 240),
) -> np.ndarray:
    canvas = frame.copy()
    moving = result.mask > 0
    if np.any(moving):
        tinted = canvas.copy()
        tinted[moving] = (
            0.35 * canvas[moving] + 0.65 * np.array(highlight, dtype=np.float32)
        ).astype(np.uint8)
        canvas = tinted

    for index, region in enumerate(result.regions):
        x, y, w, h = region.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), highlight, 2)
        label = f"ENV MOTION {index + 1}"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        label_y = max(18, y - 6)
        cv2.rectangle(
            canvas,
            (x, label_y - text_h - 4),
            (x + text_w + 8, label_y + 4),
            (20, 22, 28),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 239, 246),
            1,
        )
    return canvas
