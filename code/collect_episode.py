r"""Collect a balanced episode for E2.1 (world persistence).

Phases are time-indexed; the operator covers/uncover or moves an object when
prompted. This is a data collector, not a model.

Example:
  cd D:/Dev/maybe-useful/recognition
  $env:PYTHONPATH="code"
  .venv\\Scripts\\python.exe code/collect_episode.py `
    --condition occlusion --steps 300 --occlude-start 100 --occlude-end 170 `
    --place desk --object cup --run-id e21_occlusion_001
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import cv2

from devices.head_client import HeadClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="dshow")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--condition", choices=["self_motion", "external_motion", "occlusion", "handheld"], required=True)
    ap.add_argument("--motion-source", choices=["servo", "hand"], default="servo")
    ap.add_argument("--place", default="desk")
    ap.add_argument("--object", default="cup")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--settle", type=float, default=0.6)
    ap.add_argument("--max-step", type=float, default=8.0)
    ap.add_argument("--occlude-start", type=int, default=-1)
    ap.add_argument("--occlude-end", type=int, default=-1)
    ap.add_argument("--external-start", type=int, default=-1)
    ap.add_argument("--external-end", type=int, default=-1)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    out = DATA / args.run_id
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps({
        "run_id": args.run_id,
        "experiment": "E2.1_world_persistence",
        "condition": args.condition,
        "motion_source": args.motion_source,
        "place": args.place,
        "object": args.object,
        "steps": args.steps,
        "occlude": [args.occlude_start, args.occlude_end],
        "external": [args.external_start, args.external_end],
        "settle_ms": int(args.settle * 1000),
        "max_step_deg": args.max_step,
        "camera": args.camera,
        "backend": args.backend,
        "note": args.note,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend]
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("camera failed to open")
    for _ in range(10):
        cap.read()

    rng = random.Random(42)
    rows = []
    with HeadClient(args.port) as head:
        init = head.read_latest()
        cur_pan = init.pan if init else 0.0
        cur_tilt = init.tilt if init else 0.0
        prev_pan = prev_tilt = None
        print(f"[E2.1] {args.condition} | {args.steps} steps | object={args.object}")
        print("[E2.1] Follow prompts: COVER / UNCOVER / MOVE OBJECT / STOP MOVING")
        for step in range(args.steps):
            def warn(target, msg):
                if target > 0 and target - 30 <= step < target and (target - step) % 10 == 0:
                    print(f"\a!!! {target - step} steps until: {msg} !!!", flush=True)
            warn(args.occlude_start, "COVER the object (hand/pen)")
            warn(args.occlude_end, "UNCOVER (remove hand)")
            warn(args.external_start, "MOVE the object/person")
            warn(args.external_end, "STOP moving")
            if args.occlude_start == step:
                print("\a\n========= COVER NOW! cover the object with your hand =========\n", flush=True)
            if args.occlude_end == step:
                print("\a\n========= UNCOVER NOW! remove your hand =========\n", flush=True)
            if args.external_start == step:
                print("\a\n========= MOVE OBJECT/PERSON NOW =========\n", flush=True)
            if args.external_end == step:
                print("\a\n========= STOP MOVING =========\n", flush=True)

            if args.motion_source == "servo":
                target_pan = clamp(cur_pan + rng.uniform(-args.max_step, args.max_step), -40, 40)
                target_tilt = clamp(cur_tilt + rng.uniform(-args.max_step, args.max_step), -20, 20)
                head.send_pose(target_pan, target_tilt)
                time.sleep(args.settle)

            status = head.read_latest()
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"camera read failed at step {step}")

            if args.occlude_start <= step < args.occlude_end:
                phase = "occluded"
            elif args.external_start <= step < args.external_end:
                phase = "external_motion"
            else:
                phase = "visible"

            wall = datetime.now().astimezone()
            if status is None:
                pan = tilt = 0.0
            else:
                pan, tilt = status.pan, status.tilt
            dpan = 0.0 if prev_pan is None else pan - prev_pan
            dtilt = 0.0 if prev_tilt is None else tilt - prev_tilt
            prev_pan, prev_tilt = pan, tilt

            fname = f"frames/{step:06d}.jpg"
            cv2.imwrite(str(out / fname), frame)
            rows.append({
                "run_id": args.run_id, "experiment": "E2.1",
                "condition": args.condition, "phase": phase,
                "step": step, "wall_time": wall.isoformat(timespec="seconds"),
                "hour": f"{wall.hour + wall.minute / 60:.3f}",
                "pan": f"{pan:.3f}", "tilt": f"{tilt:.3f}",
                "dpan": f"{dpan:.3f}", "dtilt": f"{dtilt:.3f}",
                "file": fname, "place": args.place, "object": args.object,
                "motion_source": args.motion_source, "note": args.note,
            })
            if step % 20 == 0:
                print(f"{step}/{args.steps} pan={pan:.1f} tilt={tilt:.1f} phase={phase}", flush=True)

    cap.release()
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out / 'index.csv'} ({len(rows)} frames)")


if __name__ == "__main__":
    main()
