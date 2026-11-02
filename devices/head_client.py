"""Minimal serial protocol for the two-axis Claire head."""
from __future__ import annotations

import time
from dataclasses import dataclass

PAN_LIMIT = 60.0
TILT_LIMIT = 30.0


@dataclass(frozen=True)
class HeadStatus:
    timestamp_ms: int
    pan: float
    tilt: float
    target_pan: float
    target_tilt: float


def clamp_pose(pan: float, tilt: float) -> tuple[float, float]:
    return (
        max(-PAN_LIMIT, min(PAN_LIMIT, pan)),
        max(-TILT_LIMIT, min(TILT_LIMIT, tilt)),
    )


def encode_pose(pan: float, tilt: float) -> bytes:
    pan, tilt = clamp_pose(pan, tilt)
    return f"P,{pan:.2f},{tilt:.2f}\n".encode("ascii")


def parse_status(line: str) -> HeadStatus:
    parts = line.strip().split(",")
    if len(parts) != 6 or parts[0] != "S":
        raise ValueError(f"not a head status line: {line!r}")
    return HeadStatus(
        timestamp_ms=int(parts[1]),
        pan=float(parts[2]),
        tilt=float(parts[3]),
        target_pan=float(parts[4]),
        target_tilt=float(parts[5]),
    )


class HeadClient:
    def __init__(self, port: str, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self.serial = None

    def connect(self) -> None:
        import serial

        self.serial = serial.Serial(self.port, self.baudrate, timeout=0.01)
        time.sleep(2.0)

    def send_pose(self, pan: float, tilt: float) -> None:
        if self.serial is None:
            raise RuntimeError("head is not connected")
        self.serial.write(encode_pose(pan, tilt))

    def read_latest(self) -> HeadStatus | None:
        if self.serial is None:
            raise RuntimeError("head is not connected")
        latest = None
        while self.serial.in_waiting:
            line = self.serial.readline().decode("ascii", errors="replace")
            try:
                latest = parse_status(line)
            except ValueError:
                pass
        return latest

    def close(self) -> None:
        if self.serial is not None:
            self.serial.close()
            self.serial = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
