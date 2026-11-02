"""World-locked object memory under known head pose.

This is the first-principles bridge between pixels and the world:

    pixel + current head pose -> world azimuth/elevation -> belief
    world belief + current head pose -> pixel for the overlay

No motion prediction is used here. The question is narrower: when the camera
moves but the object is stationary, does the belief stay in the world?
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .belief import ObjectBelief
from .geometry import CameraModel, HeadPose, Point


@dataclass(frozen=True)
class WorldSnapshot:
    track_id: str
    azimuth: float
    elevation: float
    confidence: float
    uncertainty_deg: float
    surprise: float
    visible: bool
    last_seen: float
    pixel: Optional[Point]


class PixelLock:
    """Naive baseline: remember the last observed pixel, not the world."""

    def __init__(self) -> None:
        self.pixel: Optional[Point] = None
        self.last_seen: Optional[float] = None

    def observe(self, pixel: Optional[Point], t: float) -> None:
        if pixel is not None:
            self.pixel = pixel
            self.last_seen = t

    def snapshot(self) -> Optional[Point]:
        return self.pixel


class WorldLock:
    """One object, held in world angles, projected back into the current frame."""

    def __init__(
        self,
        camera: CameraModel,
        track_id: str = "target",
        confidence_tau: float = 5.0,
    ) -> None:
        self.camera = camera
        self.track_id = track_id
        self.belief = ObjectBelief(
            track_id,
            mode="hold",
            confidence_tau=confidence_tau,
            base_uncertainty=0.5,       # degrees
            uncertainty_rate=1.5,       # degrees / second
            max_uncertainty=15.0,
            max_speed=300.0,            # degrees / second
            surprise_scale=4.0,         # degrees
        )
        self.pixel_lock = PixelLock()

    @property
    def initialized(self) -> bool:
        return self.belief.initialized

    def reset(self) -> None:
        self.belief = ObjectBelief(
            self.track_id,
            mode="hold",
            confidence_tau=self.belief.confidence_tau,
            base_uncertainty=0.5,
            uncertainty_rate=1.5,
            max_uncertainty=15.0,
            max_speed=300.0,
            surprise_scale=4.0,
        )
        self.pixel_lock = PixelLock()

    def observe_pixel(
        self,
        pixel: Optional[Point],
        pose: HeadPose,
        t: float,
    ) -> Optional[WorldSnapshot]:
        self.pixel_lock.observe(pixel, t)
        if pixel is None:
            return self.observe_missing(t, pose)

        azimuth, elevation = self.camera.pixel_to_world_angles(pixel, pose)
        self.belief.observe((azimuth, elevation), t)
        return self.snapshot(t, pose)

    def observe_missing(self, t: float, pose: HeadPose) -> Optional[WorldSnapshot]:
        if not self.initialized:
            return None
        self.belief.observe(None, t)
        return self.snapshot(t, pose)

    def snapshot(self, t: float, pose: HeadPose) -> Optional[WorldSnapshot]:
        if not self.initialized:
            return None
        belief = self.belief.predict(t)
        pixel = self.camera.world_angles_to_pixel((belief.x, belief.y), pose)
        return WorldSnapshot(
            track_id=self.track_id,
            azimuth=belief.x,
            elevation=belief.y,
            confidence=belief.confidence,
            uncertainty_deg=belief.uncertainty,
            surprise=belief.surprise,
            visible=belief.visible,
            last_seen=belief.last_seen,
            pixel=pixel,
        )
