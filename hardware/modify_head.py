"""Parametric modifications for the camera head.

Source: Head.step from MakerWorld turret.
Changes:
  1. Relieve both outer side walls by `side_relief` mm (default 1.0) so the
     head does not bind against the fork.
  2. Cut a 7 x 4 mm connector opening in the camera face, lower-left:
       - 5 mm from the camera board's left edge
       - flush with the camera board's bottom edge
     Assumes viewing the camera face from outside (-X), with screen-left = +Y
     and screen-up = +Z. If the connector is on the other side, set
     `connector_left_sign = -1`.

Run:
  .venv\\Scripts\\python.exe hardware\\modify_head.py

Outputs:
  hardware/Head_v2.step
  hardware/Head_v2.stl
"""
from __future__ import annotations

from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(
    r"C:/Users/Lenovo/AppData/Local/Temp/MicrosoftEdgeDownloads/"
    r"704b2b92-2e4e-4e78-a5b6-d6aee4732db3/Head.step"
)
OUT_STEP = ROOT / "hardware" / "Head_v2.step"
OUT_STL = ROOT / "hardware" / "Head_v2.stl"

# Camera board / head measurements (from the STEP, mm).
CAMERA_FACE_X = -8.88
CAMERA_CENTER_Z = 94.5
CAMERA_HALF = 16.0          # 32 x 32 board
HOLE_HALF_SPACING = 13.85   # 27.7 mm pattern
SIDE_Y = 19.5               # outer side walls

# Modifications.
SIDE_RELIEF = 1.0           # mm removed from each outer side
CONNECTOR_LEFT_SIGN = 1     # +1: screen-left = +Y; -1: screen-left = -Y
CONNECTOR_FROM_LEFT = 5.0   # mm from board left edge to opening's left edge
CONNECTOR_W = 7.0
CONNECTOR_H = 4.0
CONNECTOR_DEPTH = 8.0       # cut through the front wall into the cavity


def main() -> None:
    shape = cq.importers.importStep(str(SRC))
    solid = shape.val()

    # 1) Relieve both outer side walls.
    # Box spans x/z beyond the part; only 1 mm of each side is removed.
    cut_r = (
        cq.Workplane("XY")
        .box(60, 2 * SIDE_RELIEF, 100)
        .translate((2.0, SIDE_Y, 95.0))
    )
    cut_l = (
        cq.Workplane("XY")
        .box(60, 2 * SIDE_RELIEF, 100)
        .translate((2.0, -SIDE_Y, 95.0))
    )
    solid = solid.cut(cut_r.val()).cut(cut_l.val())

    # 2) Connector opening in the camera face.
    board_left_y = CONNECTOR_LEFT_SIGN * CAMERA_HALF
    opening_left_y = board_left_y - CONNECTOR_LEFT_SIGN * CONNECTOR_FROM_LEFT
    opening_center_y = opening_left_y - CONNECTOR_LEFT_SIGN * (CONNECTOR_W / 2)
    opening_center_z = (CAMERA_CENTER_Z - CAMERA_HALF) + CONNECTOR_H / 2
    opening_center_x = CAMERA_FACE_X - CONNECTOR_DEPTH / 2 + 1.0

    connector_cut = (
        cq.Workplane("XY")
        .box(CONNECTOR_DEPTH, CONNECTOR_W, CONNECTOR_H)
        .translate((opening_center_x, opening_center_y, opening_center_z))
    )
    solid = solid.cut(connector_cut.val())

    result = cq.Workplane("XY").newObject([solid])
    cq.exporters.export(result, str(OUT_STEP))
    cq.exporters.export(result, str(OUT_STL))

    bb = solid.BoundingBox()
    print(f"bbox x[{bb.xmin:.2f},{bb.xmax:.2f}] y[{bb.ymin:.2f},{bb.ymax:.2f}] z[{bb.zmin:.2f},{bb.zmax:.2f}]")
    print(f"volume {solid.Volume():.1f} mm^3")
    print(f"opening center y={opening_center_y:.2f} z={opening_center_z:.2f}, "
          f"y[{opening_center_y - CONNECTOR_W/2:.2f},{opening_center_y + CONNECTOR_W/2:.2f}] "
          f"z[{opening_center_z - CONNECTOR_H/2:.2f},{opening_center_z + CONNECTOR_H/2:.2f}]")
    print(f"wrote {OUT_STEP}")
    print(f"wrote {OUT_STL}")


if __name__ == "__main__":
    main()
