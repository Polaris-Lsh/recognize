r"""Claire 实验台 v3：一个会话连跑多个 run，S 随时保存（终端输 ID），无时间要求。

运行：
  $env:PYTHONPATH="code"
  python code/bench.py --place desk --object pen

按键：
  A/D  pan±step   A/D/W/S=±2°，Z/X/C/V=±10°；新增：
  R    录制开/关     P    暂停/继续（调整笔/手时用）
  1/2  遮挡开始/结束   3/4  移物开始/结束   0  自定义标记
  Shift+S  保存当前 run（终端输入 run-id，存完自动清空，继续下一轮）
  F    全屏   H    帮助   ESC  退出（有数据会先问存不存）

时间完全自由：想遮多久遮多久；phase 由你按 1/2/3/4 的时刻决定。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from devices.head_client import HeadClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"
CONFIG = ROOT / "code" / "bench_config.json"
PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX = -40.0, 40.0, -20.0, 30.0

try:
    from PIL import Image, ImageDraw, ImageFont
    _FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    _FONT_S = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    _FONT_L = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


def put_text(img, text, xy, color, size="m"):
    if _HAS_PIL:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        f = _FONT_L if size == "l" else _FONT_S if size == "s" else _FONT
        d.text(xy, text, font=f, fill=tuple(color[::-1]))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def panel(img, x, y, w, h, theme, title=None):
    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(theme["panel"]), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(theme["panel_border"]), 1)
    if title:
        img = put_text(img, title, (x + 12, y + 8), tuple(theme["accent"]), "s")
    return img


def bar(img, x, y, w, h, frac, theme, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(theme["panel_border"]), -1)
    fw = int(np.clip(frac, -1, 1) * (w // 2))
    cx = x + w // 2
    cv2.rectangle(img, (min(cx, cx + fw), y + 1), (max(cx, cx + fw), y + h - 1), tuple(color), -1)
    cv2.line(img, (cx, y), (cx, y + h), tuple(theme["text_dim"]), 1)
    return img


def render(canvas, frame, state, cfg, show_help):
    th, lay = cfg["theme"], cfg["layout"]
    W = canvas.shape[1]
    top, side, tl_h = lay["topbar_h"], lay["side_panel"], lay["timeline_h"]
    img = np.full_like(canvas, tuple(th["bg"]))

    cv2.rectangle(img, (0, 0), (W, top), tuple(th["panel"]), -1)
    img = put_text(img, f"Claire 实验台 v3   buffer帧={state['frame_i']}   运行#{state['run_seq']}", (14, 10), tuple(th["text"]), "l")
    rec = "录制中" if state["recording"] else ("暂停" if state["paused"] else "待录制")
    col = tuple(th["rec"]) if state["recording"] else tuple(th["text_dim"])
    img = put_text(img, f"{rec}   事件 {len(state['events'])}   {state['clock']}   [Shift+S 保存]", (W - 500, 14), col, "m")

    vx, vy = 8, top + 6
    vw, vh = W - side - 24, canvas.shape[0] - top - tl_h - 18
    f = cv2.resize(frame, (vw, vh))
    img[vy:vy + vh, vx:vx + vw] = f
    cv2.rectangle(img, (vx, vy), (vx + vw, vy + vh), tuple(th["panel_border"]), 1)
    img = put_text(img, f"pan {state['pan']:+.1f}°  tilt {state['tilt']:+.1f}°", (vx + 10, vy + 8), tuple(th["accent"]), "m")

    sx = W - side - 8
    img = panel(img, sx, top + 6, side, 120, th, "位姿 POSE")
    img = put_text(img, f"pan  {state['pan']:+7.2f}°", (sx + 14, top + 40), tuple(th["text"]), "m")
    img = bar(img, sx + 14, top + 62, side - 28, 10, state["pan"] / 40.0, th, th["accent"])
    img = put_text(img, f"tilt {state['tilt']:+7.2f}°", (sx + 14, top + 82), tuple(th["text"]), "m")
    img = bar(img, sx + 14, top + 104, side - 28, 10, state["tilt"] / 30.0, th, th["accent2"])

    img = panel(img, sx, top + 134, side, 108, th, "动作 ACTION")
    img = put_text(img, f"dpan  {state['dpan']:+6.2f}°", (sx + 14, top + 168), tuple(th["text"]), "m")
    img = bar(img, sx + 14, top + 188, side - 28, 10, state["dpan"] / 12.0, th, th["accent"])
    img = put_text(img, f"dtilt {state['dtilt']:+6.2f}°", (sx + 14, top + 208), tuple(th["text"]), "m")
    img = bar(img, sx + 14, top + 226, side - 28, 10, state["dtilt"] / 12.0, th, th["accent2"])

    img = panel(img, sx, top + 250, side, 106, th, "统计 STATS")
    info = [f"录制时长  {state['duration']}", f"平均亮度  {state['brightness']:.0f}",
            f"相机 FPS  {state['cam_fps']:.1f}", f"场景      {state['object']} @ {state['place']}"]
    yy = top + 282
    for t in info:
        img = put_text(img, t, (sx + 14, yy), tuple(th["text_dim"]), "m")
        yy += 18

    img = panel(img, sx, top + 364, side, canvas.shape[0] - top - tl_h - 378, th, "事件 EVENTS")
    yy = top + 396
    for e in state["events"][-8:]:
        img = put_text(img, e, (sx + 12, yy), tuple(th["text"]), "s")
        yy += 16

    ty = canvas.shape[0] - tl_h
    img = panel(img, 8, ty, W - 16, tl_h - 8, th, "时间线（蓝=可见 橙=遮挡 红=外部运动）——时间由你定")
    tw = W - 40
    n = max(1, state["frame_i"])
    for i, r in enumerate(state["row_phases"]):
        c = {"occluded": th["phase_occluded"], "external_motion": th["phase_external"]}.get(r, th["phase_visible"])
        x0 = 20 + int(i / n * tw)
        x1 = 20 + int((i + 1) / n * tw)
        cv2.rectangle(img, (x0, ty + 44), (max(x0 + 1, x1), ty + 56), tuple(c), -1)
    for ev in state["event_marks"]:
        x = 20 + int(ev[0] / n * tw)
        cv2.line(img, (x, ty + 34), (x, ty + 60), tuple(th["accent"]), 2)
        img = put_text(img, ev[1], (x + 3, ty + 20), tuple(th["accent2"]), "s")

    if show_help:
        helpbar = "R=录制 P=暂停 1/2=遮挡 3/4=移物 0=标记 Shift+S=保存(ID) A/D/W/S=±2° Z/X/C/V=±10° F=全屏 ESC=退出"
        img = put_text(img, helpbar, (20, canvas.shape[0] - 18), tuple(th["text_dim"]), "s")
    return img


def save_run(out_root, state, rows, events, marks, args, cfg, run_id):
    out = out_root / run_id
    if (out / "index.csv").exists():
        print(f"[WARN] 已存在，未覆盖: {out}")
        return False
    (out / "frames").mkdir(parents=True, exist_ok=True)
    # move frames from buffer temp into run dir
    for r in rows:
        src = r["_tmp"]; dst = out / r["file"]
        Path(src).replace(dst)
        del r["_tmp"]
    cs, ce = marks.get("cover_start"), marks.get("cover_end")
    ms, me = marks.get("move_start"), marks.get("move_end")
    for r in rows:
        i = r["step"]
        if cs is not None and i >= cs and (ce is None or i < ce):
            r["phase"] = "occluded"
        elif ms is not None and i >= ms and (me is None or i < me):
            r["phase"] = "external_motion"
        else:
            r["phase"] = "visible"
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0].keys() if k != "_tmp"])
        w.writeheader(); w.writerows([{k: v for k, v in r.items() if k != "_tmp"} for r in rows])
    if events:
        with (out / "events.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "label", "wall_time"])
            w.writeheader(); w.writerows(events)
    (out / "protocol.json").write_text(json.dumps({
        "run_id": run_id, "experiment": "bench_v3", "place": args.place,
        "object": args.object, "note": args.note, "config": cfg,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out}  ({len(rows)} frames, {len(events)} events)  → 用 validate_run.py 检查")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", default="desk")
    ap.add_argument("--object", default="pen")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="dshow")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--note", default="")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--windowed", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    th = cfg["theme"]
    step, step_big = cfg["control"]["step_deg"], cfg["control"]["step_deg_big"]
    fps_target = args.fps
    fullscreen = cfg["layout"]["fullscreen"] and not args.windowed

    tmp = DATA / "_bench_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    if not cap.isOpened():
        raise SystemExit("camera failed to open")
    head = HeadClient(args.port)
    head.connect()

    state = {"recording": False, "paused": False, "frame_i": 0, "pan": 0.0, "tilt": 0.0,
             "dpan": 0.0, "dtilt": 0.0, "events": [], "event_marks": [], "row_phases": [],
             "clock": "", "duration": "00:00", "brightness": 0.0, "cam_fps": 0.0,
             "place": args.place, "object": args.object, "run_seq": 1}
    rows, events, marks = [], [], {}
    prev_pose, last_capture, t_rec0 = None, 0.0, None
    fps_est = []
    win = "Claire bench"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def log_event(label):
        idx = state["frame_i"] if state["recording"] else -1
        now = datetime.now().astimezone()
        events.append({"step": idx, "label": label, "wall_time": now.isoformat(timespec="seconds")})
        if idx >= 0:
            state["event_marks"].append((idx, label))
        state["events"].append(f"{now.strftime('%H:%M:%S')}  {label} @{idx}")
        print(state["events"][-1], flush=True)

    def do_save():
        if not rows:
            print("[WARN] buffer 为空"); return
        cv2.imshow(win, render(np.zeros((720, 1280, 3), np.uint8), last_frame[0], state, cfg, False))
        cv2.waitKey(100)
        rid = input(">> 保存：请输入 run-id（如 A1/B3/C2）: ").strip()
        if not rid:
            print("[CANCEL] 未保存"); return
        if save_run(DATA, state, rows, events, marks, args, cfg, rid):
            rows.clear(); events.clear(); marks.clear()
            state["frame_i"] = 0; state["events"] = []; state["event_marks"] = []
            state["row_phases"] = []; state["duration"] = "00:00"
            state["recording"] = False; state["paused"] = False
            state["run_seq"] += 1
            t_rec0[0] = None

    last_frame = [None]
    t_rec0 = [None]
    show_help = True
    print(__doc__)
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            last_frame[0] = frame
            fps_est.append(t0)
            if len(fps_est) > 20:
                fps_est.pop(0)
            if len(fps_est) > 1:
                state["cam_fps"] = (len(fps_est) - 1) / max(1e-6, fps_est[-1] - fps_est[0])
            state["brightness"] = float(frame.mean())
            state["clock"] = datetime.now().strftime("%H:%M:%S")

            st = head.read_latest()
            if st is not None:
                state["dpan"] = st.pan - state["pan"] if prev_pose is not None else 0.0
                state["dtilt"] = st.tilt - state["tilt"] if prev_pose is not None else 0.0
                state["pan"], state["tilt"] = st.pan, st.tilt
                prev_pose = (st.pan, st.tilt)

            now = time.time()
            if state["recording"] and not state["paused"] and now - last_capture >= 1.0 / fps_target:
                last_capture = now
                if t_rec0[0] is None:
                    t_rec0[0] = now
                i = state["frame_i"]
                fname = f"frames/{i:06d}.jpg"
                tmp_path = tmp / f"{now:.6f}_{i:06d}.jpg"
                cv2.imwrite(str(tmp_path), frame)
                wall = datetime.now().astimezone()
                rows.append({
                    "run_id": "buffer", "experiment": "bench_v3", "condition": "manual",
                    "phase": "", "step": i, "wall_time": wall.isoformat(timespec="seconds"),
                    "hour": f"{wall.hour + wall.minute / 60:.3f}",
                    "pan": f"{state['pan']:.3f}", "tilt": f"{state['tilt']:.3f}",
                    "dpan": f"{state['dpan']:.3f}", "dtilt": f"{state['dtilt']:.3f}",
                    "file": fname, "place": args.place, "object": args.object,
                    "motion_source": "manual", "note": args.note, "_tmp": str(tmp_path),
                })
                state["row_phases"].append("visible")
                state["frame_i"] += 1
                state["duration"] = f"{int(now - t_rec0[0]) // 60:02d}:{int(now - t_rec0[0]) % 60:02d}"

            canvas = np.zeros((720, 1280, 3), np.uint8)
            disp = render(canvas, frame, state, cfg, show_help)
            cv2.imshow(win, disp)
            k = cv2.waitKey(20) & 0xFF
            if k == 27:
                if rows:
                    ans = input(">> 有未保存数据。输入 run-id 保存退出，直接回车丢弃: ").strip()
                    if ans:
                        save_run(DATA, state, rows, events, marks, args, cfg, ans)
                break
            elif k == ord("r"):
                state["recording"] = not state["recording"]
                state["paused"] = False
                log_event("REC_START" if state["recording"] else "REC_STOP")
            elif k == ord("p"):
                state["paused"] = not state["paused"]
                log_event("PAUSE" if state["paused"] else "RESUME")
            elif k == ord("S"):  # Shift+S = 保存
                do_save()
            elif k == ord("a"):
                head.send_pose(np.clip(state["pan"] - step, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("d"):
                head.send_pose(np.clip(state["pan"] + step, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("w"):
                head.send_pose(state["pan"], np.clip(state["tilt"] + step, TILT_MIN, TILT_MAX))
            elif k == ord("s"):
                head.send_pose(state["pan"], np.clip(state["tilt"] - step, TILT_MIN, TILT_MAX))
            elif k == ord("z"):
                head.send_pose(np.clip(state["pan"] - step_big, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("x"):
                head.send_pose(np.clip(state["pan"] + step_big, PAN_MIN, PAN_MAX), state["tilt"])
            elif k == ord("c"):
                head.send_pose(state["pan"], np.clip(state["tilt"] + step_big, TILT_MIN, TILT_MAX))
            elif k == ord("v"):
                head.send_pose(state["pan"], np.clip(state["tilt"] - step_big, TILT_MIN, TILT_MAX))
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
            elif k == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif k == ord("h"):
                show_help = not show_help
    finally:
        cap.release(); head.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
