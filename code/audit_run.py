"""Audit a run: action vs frame-difference correlation.

A low correlation means the servo action does not explain the visual change
(e.g. handheld motion, loose camera, static camera). Such a run cannot be used
as an action-conditioned A test.

Run:
  $env:PYTHONPATH="code"
  .venv\\Scripts\\python.exe code/audit_run.py data/experiments/test_bed_001
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--min-corr", type=float, default=0.30)
    args = ap.parse_args()

    rows = list(csv.DictReader((args.run / "index.csv").open(encoding="utf-8")))
    prev = None
    actions, diffs = [], []
    for row in rows:
        im = cv2.imread(str(args.run / row["file"]))
        if im is None:
            continue
        if prev is not None:
            diff = float(np.abs(im.astype(np.float32) - prev.astype(np.float32)).mean())
            action = float(np.hypot(float(row["dpan"]), float(row["dtilt"])))
            actions.append(action)
            diffs.append(diff)
        prev = im

    a = np.asarray(actions); d = np.asarray(diffs)
    corr = float(np.corrcoef(a, d)[0, 1]) if len(a) > 2 else float("nan")
    small = len(a) < 20
    usable = (corr >= args.min_corr) if not small else None
    result = {
        "run": args.run.name,
        "pairs": len(a),
        "action_median_deg": float(np.median(a)) if len(a) else None,
        "framediff_median": float(np.median(d)) if len(d) else None,
        "action_framediff_corr": corr,
        "usable_for_A": usable,
        "status": "small_sample" if small else ("pass" if corr >= args.min_corr else "suspect"),
        "min_corr": args.min_corr,
        "note": "small samples only warn; do not reject camera based on correlation alone",
    }
    print(result)
    if result["usable_for_A"] is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
