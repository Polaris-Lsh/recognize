"""Formal session collector for the two-axis sensorimotor experiment.

Examples:
  # fixed test set (never train on this)
  .venv\\Scripts\\python.exe -m experiments.collect_session \
      --port COM4 --camera 1 --steps 200 --split test --strategy grid \
      --run-id test_01 --scene desk_a

  # main random-experience set
  .venv\\Scripts\\python.exe -m experiments.collect_session \
      --port COM4 --camera 1 --steps 1200 --split train --strategy random \
      --run-id train_random_01 --scene desk_a

  # coverage-driven exploration
  .venv\\Scripts\\python.exe -m experiments.collect_session \
      --port COM4 --camera 1 --steps 1200 --split train --strategy coverage \
      --run-id train_cover_01 --scene desk_a

Data:
  data/experiments/<run_id>/
    protocol.json
    index.csv
    frames/*.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

from devices.head_client import HeadClient, HeadStatus, PAN_LIMIT, TILT_LIMIT

ROOT = Path(__file__).resolve().parents[2]
PAN_VALUES = (-40.0, -20.0, 0.0, 20.0, 40.0)
TILT_VALUES = (-20.0, 0.0, 20.0)


def wait_for_pose(head: HeadClient, pan: float, tilt: float, timeout: float = 3.0) -> HeadStatus:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        status = head.read_latest()
        if status is not None:
            last = status
            if abs(status.pan - pan) < 1.2 and abs(status.tilt - tilt) < 1.2:
                return status
        time.sleep(0.03)
    if last is None:
        raise RuntimeError("no status from head; firmware/port?")
    raise RuntimeError(f"pose not reached: target=({pan:.1f},{tilt:.1f}) last={last}")


def grid_pose(i: int) -> tuple[float, float]:
    grid = [(p, t) for p in PAN_VALUES for t in TILT_VALUES]
    return grid[i % len(grid)]


def bin_key(pan: float, tilt: float) -> tuple[int, int]:
    # 5 x 3 bins over the usable range.
    pi = min(4, max(0, int((pan + PAN_LIMIT) / (2 * PAN_LIMIT) * 5)))
    ti = min(2, max(0, int((tilt + TILT_LIMIT) / (2 * TILT_LIMIT) * 3)))
    return pi, ti


def pose_in_bin(pi: int, ti: int, rng: random.Random) -> tuple[float, float]:
    pan0 = -PAN_LIMIT + (pi + 0.5) * (2 * PAN_LIMIT / 5)
    tilt0 = -TILT_LIMIT + (ti + 0.5) * (2 * TILT_LIMIT / 3)
    return (
        max(-PAN_LIMIT + 2, min(PAN_LIMIT - 2, pan0 + rng.uniform(-3, 3))),
        max(-TILT_LIMIT + 2, min(TILT_LIMIT - 2, tilt0 + rng.uniform(-2, 2))),
    )


def choose_pose(
    strategy: str,
    step: int,
    rng: random.Random,
    counts: dict[tuple[int, int], int],
    error_map: dict[str, float] | None,
    current: tuple[float, float],
    max_step: float,
) -> tuple[float, float]:
    if strategy == "grid":
        return grid_pose(step)

    cur_pan, cur_tilt = current

    def clamp_pose(pan: float, tilt: float) -> tuple[float, float]:
        return (
            max(-40.0, min(40.0, pan)),
            max(-20.0, min(20.0, tilt)),
        )

    def small_step() -> tuple[float, float]:
        return clamp_pose(
            cur_pan + rng.uniform(-max_step, max_step),
            cur_tilt + rng.uniform(-max_step, max_step),
        )

    if strategy == "random":
        return small_step()

    # For coverage/error, sample local candidates and pick by the policy.
    candidates = [small_step() for _ in range(12)]
    if strategy == "coverage":
        scored = [(counts.get(bin_key(p, t), 0), p, t) for p, t in candidates]
        best = min(s[0] for s in scored)
        return rng.choice([(p, t) for c, p, t in scored if c == best])
    if strategy == "error":
        if not error_map:
            raise RuntimeError("--error-map required for strategy=error")
        scored = [(error_map.get(f"{bin_key(p, t)[0]},{bin_key(p, t)[1]}", 0.0), p, t) for p, t in candidates]
        best = max(s[0] for s in scored)
        return rng.choice([(p, t) for e, p, t in scored if abs(e - best) < 1e-9])
    raise ValueError(strategy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--strategy", choices=["grid", "random", "coverage", "error"], default="random")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--scene", default="desk_a")
    parser.add_argument("--place", default="", help="alias for scene/place id")
    parser.add_argument("--note", default="")
    parser.add_argument("--settle", type=float, default=0.6)
    parser.add_argument("--max-step", type=float, default=12.0, help="max degrees per step for random/coverage/error")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--error-map", default="")
    parser.add_argument("--out", default=str(ROOT / "data" / "experiments"))
    args = parser.parse_args()

    place = args.place or args.scene
    run_id = args.run_id or f"{args.split}_{args.strategy}_{int(time.time())}"
    out = Path(args.out) / run_id
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend]
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not opened (backend={args.backend})")
    for _ in range(15):
        cap.read()

    error_map = None
    if args.error_map:
        error_map = json.loads(Path(args.error_map).read_text(encoding="utf-8"))

    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_hash = ""

    protocol = {
        "run_id": run_id,
        "phase": args.split,
        "strategy": args.strategy,
        "scene_id": place,
        "settle_ms": int(args.settle * 1000),
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "camera": args.camera,
        "backend": args.backend,
        "port": args.port,
        "steps": args.steps,
        "pan_limit": PAN_LIMIT,
        "tilt_limit": TILT_LIMIT,
        "git_hash": git_hash,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": args.note,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict] = []
    counts: dict[tuple[int, int], int] = defaultdict(int)
    prev_pan = prev_tilt = None

    with HeadClient(args.port) as head:
        init = head.read_latest()
        cur_pan = init.pan if init is not None else 0.0
        cur_tilt = init.tilt if init is not None else 0.0
        for step in range(args.steps):
            pan, tilt = choose_pose(args.strategy, step, rng, counts, error_map, (cur_pan, cur_tilt), args.max_step)
            head.send_pose(pan, tilt)
            status = wait_for_pose(head, pan, tilt)
            time.sleep(args.settle)
            settled = head.read_latest() or status

            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"camera read failed at step {step}")
            name = f"{step:06d}.jpg"
            cv2.imwrite(str(frames_dir / name), frame)

            if prev_pan is None:
                dpan = dtilt = 0.0
            else:
                dpan = settled.pan - prev_pan
                dtilt = settled.tilt - prev_tilt
            cur_pan, cur_tilt = settled.pan, settled.tilt
            prev_pan, prev_tilt = settled.pan, settled.tilt
            counts[bin_key(settled.pan, settled.tilt)] += 1

            wall_dt = datetime.now().astimezone()
            rows.append({
                "run_id": run_id,
                "phase": args.split,
                "strategy": args.strategy,
                "split": args.split,
                "frame_id": step,
                "timestamp_ms": settled.timestamp_ms,
                "wall_time": wall_dt.isoformat(timespec="seconds"),
                "hour": f"{wall_dt.hour + wall_dt.minute / 60:.3f}",
                "pan": f"{settled.pan:.3f}",
                "tilt": f"{settled.tilt:.3f}",
                "target_pan": f"{pan:.3f}",
                "target_tilt": f"{tilt:.3f}",
                "dpan": f"{dpan:.3f}",
                "dtilt": f"{dtilt:.3f}",
                "file": f"frames/{name}",
                "scene_id": place,
                "settle_ms": int(args.settle * 1000),
                "width": args.width,
                "height": args.height,
            })
            if step % 20 == 0:
                print(f"{step}/{args.steps} pan={settled.pan:+.1f} tilt={settled.tilt:+.1f}")

    cap.release()
    index_path = out / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {index_path} ({len(rows)} frames)")
    print(f"protocol: {out / 'protocol.json'}")


if __name__ == "__main__":
    main()
