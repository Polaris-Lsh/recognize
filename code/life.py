r"""Perpetual Runtime v0：持续闭环经验流 + 内在驱力（生存模式）。

每帧：obs → 更新信念/证据 → 计算惊讶 → 驱力选动作 → 下一帧。
因果对齐：日志里 action_t 就是产生 obs_{t+1} 的动作。
驱力（v0）：高惊讶区域方向优先（信息增益），否则随机小步；--drive random 为放养对照。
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
import numpy as np

from devices.head_client import HeadClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "life"
PS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="life_001")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", default="dshow")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--drive", choices=["curiosity", "random"], default="curiosity")
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--max-step", type=float, default=6.0)
    args = ap.parse_args()

    out = DATA / args.run_id
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera, {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    if not cap.isOpened():
        raise SystemExit("camera failed")
    for _ in range(10):
        cap.read()

    rng = random.Random(42)
    belief = None            # 世界状态（灰度缩略图，永不 reset）
    surprise_prev = 0.0
    last_dir = (0, 0)
    rows = []

    with HeadClient(args.port) as head:
        st = head.read_latest()
        cur = [st.pan if st else 0.0, st.tilt if st else 0.0]
        for step in range(args.steps):
            # 内在驱力：上一帧惊讶高 → 沿原方向再看（信息增益）；否则随机探索
            if args.drive == "curiosity" and surprise_prev > 0.05:
                d = last_dir
            else:
                d = (rng.uniform(-args.max_step, args.max_step), rng.uniform(-args.max_step, args.max_step))
            target = [float(np.clip(cur[0] + d[0], -40, 40)), float(np.clip(cur[1] + d[1], -20, 30))]
            head.send_pose(*target)
            time.sleep(args.settle)

            ok, frame = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(cv2.resize(frame, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            st = head.read_latest()
            if st:
                cur = [st.pan, st.tilt]
            if belief is None:
                belief = g
            surprise = float(np.abs(g - belief).mean())
            belief = 0.9 * belief + 0.1 * g     # 慢更新的世界状态
            surprise_prev = surprise
            last_dir = d

            wall = datetime.now().astimezone()
            fname = f"frames/{step:06d}.jpg"
            cv2.imwrite(str(out / fname), frame)
            rows.append({
                "step": step, "wall_time": wall.isoformat(timespec="seconds"),
                "pan": f"{cur[0]:.3f}", "tilt": f"{cur[1]:.3f}",
                "action_dpan": f"{d[0]:.3f}", "action_dtilt": f"{d[1]:.3f}",
                "surprise": f"{surprise:.4f}", "drive": args.drive, "file": fname,
            })
            if step % 10 == 0:
                print(f"{step}/{args.steps} pan={cur[0]:.1f} tilt={cur[1]:.1f} surprise={surprise:.4f}", flush=True)

    cap.release()
    with (out / "stream.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out / "protocol.json").write_text(json.dumps({
        "run_id": args.run_id, "drive": args.drive, "steps": args.steps,
        "note": "perpetual runtime v0; action_t -> obs_{t+1} causal",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    surp = [float(r["surprise"]) for r in rows]
    print(f"[LIFE] saved {out}  steps={len(rows)}  mean_surprise={np.mean(surp):.4f}  max={np.max(surp):.4f}")


if __name__ == "__main__":
    main()
