"""Camera geometry for a moving two-axis head.

Coordinates:
- Camera frame: x right, y down, z forward (matches image pixels).
- Head/world frame at zero pose: x right, y down, z forward.
- Azimuth: positive to the right; elevation: positive upward.
- Pose rotation: world_from_camera = Rx(tilt) @ Ry(pan).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

Point = tuple[float, float]
Angles = tuple[float, float]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _matmul(a, b):
    return tuple(
        tuple(sum(a[row][k] * b[k][col] for k in range(3)) for col in range(3))
        for row in range(3)
    )


def _matvec(matrix, vector):
    return tuple(
        sum(matrix[row][col] * vector[col] for col in range(3))
        for row in range(3)
    )


def _transpose(matrix):
    return tuple(tuple(matrix[col][row] for col in range(3)) for row in range(3))


def rotation_x(angle_rad: float):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def rotation_y(angle_rad: float):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _normalize(vector):
    length = math.sqrt(sum(value * value for value in vector))
    if length < 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return tuple(value / length for value in vector)


@dataclass(frozen=True)
class HeadPose:
    pan_deg: float = 0.0
    tilt_deg: float = 0.0

    def rotation(self):
        return _matmul(
            rotation_x(math.radians(self.tilt_deg)),
            rotation_y(math.radians(self.pan_deg)),
        )


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_horizontal_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float,
    ) -> "CameraModel":
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        if not 0.0 < horizontal_fov_deg < 180.0:
            raise ValueError("horizontal FOV must be between 0 and 180 degrees")
        fx = (width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
        return cls(width, height, fx, fx, (width - 1) / 2.0, (height - 1) / 2.0)

    def matrix(self):
        return (
            (self.fx, 0.0, self.cx),
            (0.0, self.fy, self.cy),
            (0.0, 0.0, 1.0),
        )

    def pixel_to_camera_ray(self, pixel: Point):
        u, v = pixel
        return _normalize(((u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0))

    def camera_ray_to_pixel(self, ray) -> Optional[Point]:
        x, y, z = ray
        if z <= 1e-9:
            return None
        return self.cx + self.fx * x / z, self.cy + self.fy * y / z

    def pixel_to_world_angles(self, pixel: Point, pose: HeadPose) -> Angles:
        ray = self.pixel_to_camera_ray(pixel)
        world = _matvec(pose.rotation(), ray)
        az = math.degrees(math.atan2(world[0], world[2]))
        el = math.degrees(math.asin(_clamp(-world[1], -1.0, 1.0)))
        return az, el

    def world_angles_to_pixel(self, angles: Angles, pose: HeadPose) -> Optional[Point]:
        az, el = map(math.radians, angles)
        world = (
            math.sin(az) * math.cos(el),
            -math.sin(el),
            math.cos(az) * math.cos(el),
        )
        camera = _matvec(_transpose(pose.rotation()), world)
        return self.camera_ray_to_pixel(camera)


def _invert_matrix(matrix):
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    determinant = (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )
    if abs(determinant) < 1e-12:
        raise ValueError("matrix is not invertible")
    inverse = (
        ((e * i - f * h), -(b * i - c * h), (b * f - c * e)),
        (-(d * i - f * g), (a * i - c * g), -(a * f - c * d)),
        ((d * h - e * g), -(a * h - b * g), (a * e - b * d)),
    )
    return tuple(
        tuple(value / determinant for value in row) for row in inverse
    )


def homography_between_poses(
    camera: CameraModel,
    previous: HeadPose,
    current: HeadPose,
):
    """Map pixels from the previous pose into the current image.

    Pure head rotation gives H = K · R_currentᵀ · R_previous · K⁻¹.
    This is the ego-motion compensation term: static world points should
    align after warping, while independently moving objects remain residual.
    """
    k = camera.matrix()
    rotation = _matmul(_transpose(current.rotation()), previous.rotation())
    return _matmul(k, _matmul(rotation, _invert_matrix(k)))
