"""Object-level beliefs with timestamped prediction and online adaptation.

The coordinate units are caller-defined: normalized image coordinates in the
original demo, or world azimuth/elevation in degrees for world-lock mode.
Velocities are units per second.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

Point = Tuple[float, float]

MODES = ("hold", "constant_velocity", "adaptive")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class BeliefSnapshot:
    track_id: str
    x: float
    y: float
    vx: float
    vy: float
    confidence: float
    uncertainty: float
    surprise: float
    visible: bool
    last_seen: float
    motion_weight: float
    prediction_weight: float

    @property
    def position(self) -> Point:
        return self.x, self.y

    def position_after(self, dt: float) -> Point:
        dt = max(0.0, dt)
        return (
            self.x + self.prediction_weight * self.vx * dt,
            self.y + self.prediction_weight * self.vy * dt,
        )


@dataclass
class ObjectBelief:
    track_id: str
    mode: str = "adaptive"
    learning_rate: float = 0.20
    velocity_tau: float = 0.12
    confidence_tau: float = 3.0
    base_uncertainty: float = 0.012
    uncertainty_rate: float = 0.055
    max_uncertainty: float = 0.35
    max_speed: float = 2.0
    surprise_scale: float = 0.15

    def __post_init__(self) -> None:
        self.set_mode(self.mode)
        self.initialized = False
        self.x = 0.5
        self.y = 0.5
        self.vx = 0.0
        self.vy = 0.0
        self.anchor_t = 0.0
        self.last_seen = 0.0
        self.visible = False
        self.surprise = 0.0
        self.motion_weight = 0.5

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}; expected one of {MODES}")
        self.mode = mode

    @property
    def prediction_weight(self) -> float:
        if self.mode == "hold":
            return 0.0
        if self.mode == "constant_velocity":
            return 1.0
        return self.motion_weight

    def predict(self, t: float) -> BeliefSnapshot:
        if not self.initialized:
            raise RuntimeError("cannot predict before the first observation")
        dt = max(0.0, t - self.anchor_t)
        age = max(0.0, t - self.last_seen)
        weight = self.prediction_weight
        confidence = 1.0 if self.visible else math.exp(-age / self.confidence_tau)
        uncertainty = min(
            self.max_uncertainty,
            self.base_uncertainty + self.uncertainty_rate * age,
        )
        return BeliefSnapshot(
            track_id=self.track_id,
            x=self.x + weight * self.vx * dt,
            y=self.y + weight * self.vy * dt,
            vx=self.vx,
            vy=self.vy,
            confidence=confidence,
            uncertainty=uncertainty,
            surprise=self.surprise,
            visible=self.visible,
            last_seen=self.last_seen,
            motion_weight=self.motion_weight,
            prediction_weight=weight,
        )

    def observe(self, observation: Optional[Point], t: float) -> BeliefSnapshot:
        if self.initialized and t < self.anchor_t:
            raise ValueError("observation timestamps must be monotonic")

        if observation is None:
            if not self.initialized:
                raise RuntimeError("cannot miss an object before discovering it")
            self.visible = False
            self.surprise = 0.0
            return self.predict(t)

        x, y = observation
        if not self.initialized:
            self.initialized = True
            self.x, self.y = x, y
            self.anchor_t = t
            self.last_seen = t
            self.visible = True
            self.surprise = 0.0
            return self.predict(t)

        dt = max(0.0, t - self.anchor_t)
        weight = self.prediction_weight
        predicted_x = self.x + weight * self.vx * dt
        predicted_y = self.y + weight * self.vy * dt
        error_x = x - predicted_x
        error_y = y - predicted_y
        residual = math.hypot(error_x, error_y)
        self.surprise = _clamp(residual / self.surprise_scale, 0.0, 1.0)

        if self.mode == "adaptive" and dt > 1e-6:
            derivative_x = self.vx * dt
            derivative_y = self.vy * dt
            denominator = derivative_x**2 + derivative_y**2
            if denominator > 1e-8:
                normalized_gradient = (
                    error_x * derivative_x + error_y * derivative_y
                ) / (denominator + 1e-6)
                self.motion_weight = _clamp(
                    self.motion_weight + self.learning_rate * normalized_gradient,
                    0.0,
                    1.0,
                )

        if dt > 1e-6:
            measured_vx = (x - self.x) / dt
            measured_vy = (y - self.y) / dt
            speed = math.hypot(measured_vx, measured_vy)
            if speed > self.max_speed:
                scale = self.max_speed / speed
                measured_vx *= scale
                measured_vy *= scale
            alpha = 1.0 - math.exp(-dt / self.velocity_tau)
            self.vx += alpha * (measured_vx - self.vx)
            self.vy += alpha * (measured_vy - self.vy)

        self.x, self.y = x, y
        self.anchor_t = t
        self.last_seen = t
        self.visible = True
        return self.predict(t)


class BeliefWorld:
    """A small object-centric world: beliefs persist without observations."""

    def __init__(self, default_mode: str = "adaptive") -> None:
        if default_mode not in MODES:
            raise ValueError(f"unknown mode: {default_mode}")
        self.default_mode = default_mode
        self.tracks: Dict[str, ObjectBelief] = {}

    def observe(
        self,
        track_id: str,
        observation: Optional[Point],
        t: float,
    ) -> Optional[BeliefSnapshot]:
        if track_id not in self.tracks:
            if observation is None:
                return None
            self.tracks[track_id] = ObjectBelief(track_id, self.default_mode)
        return self.tracks[track_id].observe(observation, t)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.default_mode = mode
        for track in self.tracks.values():
            track.set_mode(mode)

    def snapshots(self, t: float):
        return [track.predict(t) for track in self.tracks.values() if track.initialized]

    def reset(self) -> None:
        self.tracks.clear()
