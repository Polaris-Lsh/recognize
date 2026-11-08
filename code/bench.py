r"""Claire 实验台：手动设计与执行实验。

你控制一切：什么时候转头、什么时候遮、什么时候移动物体。
数据格式与现有分析管线兼容（frames/ + index.csv + events.csv + protocol.json）。

运行：
  cd D:\Dev\maybe-useful\recognition
  $env:PYTHONPATH="code"
  .venv\Scripts\python.exe code\bench.py --run-id my_exp_001 --place shelf --object pen

按键：
  A/D        pan ∓2°        Z/X   pan ∓10°
  W/S        tilt ±2°       C/V   tilt ±10°
  R          开始/停止录制（约 2 帧/秒）
  1 / 2      标记 遮挡开始 / 遮挡结束
  3 / 4      标记 移动物体开始 / 结束
  0          自定义标记（记录到 events.csv）
  ESC        退出并保存
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from devices.head_client import HeadClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"

PAN_MIN, PAN_MAX = -40.0, 40.0
TILT_MIN, TILT_MAX = -20.0, 30.0


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def draw_hud(img, state):
    h, w = img.shape[:2]
    lines = [
        f"run: {state['run_id']}   {'REC' if state['recording'] else 'STOP'}   frames={state['frame_i']}",
        f"pose: pan={state['pan']:+6.1f}  tilt={state['tilt']:+6.1f}   ({state['place']}/{state['object']})",
        "keys: A/D,W/S=2deg  Z/X,C/V=10deg  R=record  1/2=cover  3/4=move  0=mark  ESC=quit",
    ]
    y = 18
    for ln in lines:
        cv2.putText(img, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        y += 18
    # recent events, bottom-left
    ev = state["events"][-5:]
    y = h - 12 - 16 * len(ev)
    for e in ev:
        cv2.putText(img, e, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, e, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y += 16
    if state["recording"]:
        cv2.circle(img, (w - 20, 20), 8, (0, 0, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--place", default="shelf")
    ap.add_argument("--object", default="pen")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="dshow")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    out = DATA / args.run_id
    if (out / "index.csv").exists():
        raise SystemExit(f"run already exists: {out}")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps({
        "run_id": args.run_id, "experiment": "bench_manual",
        "place": args.place, "object": args.object, "note": args.note,
        "fps": args.fps, "camera": args.camera, "backend": args.backend,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    cap = cv2.VideoCapture(args.camera, {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    if not cap.isOpened():
        raise SystemExit("camera failed to open")
    head = HeadClient(args.port)
    head.connect()

    state = {
        "run_id": args.run_id, "place": args.place, "object": args.object,
        "recording": False, "frame_i": 0, "pan": 0.0, "tilt": 0.0,
        "events": [],
    }
    rows, events = [], []
    marks = {}
    prev_pose = None
    last_capture = 0.0

    def log_event(label):
        idx = state["frame_i"] if state["recording"] else -1
        now = datetime.now().astimezone()
        events.append({"step": idx, "label": label, "wall_time": now.isoformat(timespec="seconds")})
        state["events"].append(f"[{now.strftime('%H:%M:%S')}] {label} @frame {idx}")
        print(state["events"][-1], flush=True)

    print(__doc__)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            st = head.read_latest()
            if st is not None:
                state["pan"], state["tilt"] = st.pan, st.tilt

            now = time.time()
            if state["recording"] and now - last_capture >= 1.0 / args.fps:
                last_capture = now
                i = state["frame_i"]
                fname = f"frames/{i:06d}.jpg"
                cv2.imwrite(str(out / fname), frame)
                wall = datetime.now().astimezone()
                if prev_pose is None:
                    dpan = dtilt = 0.0
                else:
                    dpan = state["pan"] - prev_pose[0]
                    dtilt = state["tilt"] - prev_pose[1]
                prev_pose = (state["pan"], state["tilt"])
                rows.append({
                    "run_id": args.run_id, "experiment": "bench_manual",
                    "condition": "manual", "phase": "",
                    "step": i, "wall_time": wall.isoformat(timespec="seconds"),
                    "hour": f"{wall.hour + wall.minute / 60:.3f}",
                    "pan": f"{state['pan']:.3f}", "tilt": f"{state['tilt']:.3f}",
                    "dpan": f"{dpan:.3f}", "dtilt": f"{dtilt:.3f}",
                    "file": fname, "place": args.place, "object": args.object,
                    "motion_source": "manual", "note": args.note,
                })
                state["frame_i"] += 1

            disp = draw_hud(frame.copy(), state)
            cv2.imshow("Claire bench", disp)
            k = cv2.waitKey(20) & 0xFF
            if k == 27:  # ESC
                break
            elif k == ord("r"):
                state["recording"] = not state["recording"]
                log_event("REC_START" if state["recording"] else "REC_STOP")
            elif k == ord("a"):
                head.send_pose(clamp(state["pan"] - 2, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("d"):
                head.send_pose(clamp(state["pan"] + 2, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("w"):
                head.send_pose(state["pan"], clamp(state["tilt"] + 2, TILT_MIN, TILT_MAX))
            elif k == ord("s"):
                head.send_pose(state["pan"], clamp(state["tilt"] - 2, TILT_MIN, TILT_MAX))
            elif k == ord("z"):
                head.send_pose(clamp(state["pan"] - 10, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("x"):
                head.send_pose(clamp(state["pan"] + 10, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("c"):
                head.send_pose(state["pan"], clamp(state["tilt"] + 10, TILT_MIN, TILT_MAX))
            elif k == ord("v"):
                head.send_pose(state["pan"], clamp(state["tilt"] - 10, TILT_MIN, TILT_MAX))
            elif k == ord("1"):
                marks["cover_start"] = state["frame_i"]; log_event("COVER_START")
            elif k == ord("2"):
                marks["cover_end"] = state["frame_i"]; log_event("COVER_END")
            elif k == ord("3"):
                marks["move_start"] = state["frame_i"]; log_event("MOVE_START")
            elif k == ord("4"):
                marks["move_end"] = state["frame_i"]; log_event("MOVE_END")
            elif k == ord("0"):
                log_event("MARK")
    finally:
        # derive phase from marks
        cs, ce = marks.get("cover_start"), marks.get("cover_end")
        ms, me = marks.get("move_start"), marks.get("move_end")
        for r in rows:
            i = r["step"]
            if cs is not None and (ce is None or i < ce) and i >= cs:
                r["phase"] = "occluded"
            elif ms is not None and (me is None or i < me) and i >= ms:
                r["phase"] = "external_motion"
            else:
                r["phase"] = "visible"
        if rows:
            with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
        if events:
            with (out / "events.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["step", "label", "wall_time"])
                w.writeheader(); w.writerows(events)
        print(f"saved {out} ({len(rows)} frames, {len(events)} events)")
        cap.release()
        head.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
