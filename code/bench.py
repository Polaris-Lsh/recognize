r"""Claire 实验台 v4：引导式。R 开始 → 每步 HUD 提示 → Tab 确认（自动打标/自动编号保存）。

运行：
  $env:PYTHONPATH="code"
  python code/bench.py --protocol A --place desk --object pen     # A 一致
  python code/bench.py --protocol B --place desk --object pen     # B 违反（笔移出）
  python code/bench.py --protocol C --place desk --object pen     # C 对照（手动笔不动）

键：
  R        开始实验（开始录制+引导）
  Tab      确认当前步骤（自动事件标记；最后一步=保存并自动编号 A1/A2…）
  N N      作废本轮并重来（连按两次确认）
  Ctrl+S   立即保存（自动编号）
  O        切换 A/B/C 协议（未录制时）
  P        暂停/继续
  A/D W/S  ±2°   Z/X C/V  ±10°   F 全屏   H 帮助   ESC 退出
时间完全自由：引导只说“做什么”，不说“做多久”。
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
    _FONT_L = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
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


def guide_steps(proto):
    A = [
        ("① 把笔放好在画面中（全程可见的位置）", None),
        ("② 自然静置（遮挡前基线），想好就按 Tab", None),
        ("③ 现在用手遮住笔 → 遮好后按 Tab", "COVER_START"),
        ("④ 保持遮挡（笔不要动），想揭开时按 Tab", None),
        ("⑤ 移开手（笔应在原位）→ 按 Tab", "COVER_END"),
        ("⑥ 自然静置（揭幕段）→ 按 Tab 保存本轮", "SAVE"),
    ]
    B = [
        ("① 把笔放好在画面中", None),
        ("② 自然静置（遮挡前基线）→ 按 Tab", None),
        ("③ 现在用手遮住笔 → 遮好后按 Tab", "COVER_START"),
        ("④ 保持遮挡，把笔完全移出画面（放桌下！）→ 完成后按 Tab", "MOVE_START"),
        ("⑤ 继续遮一会儿，然后移开手（笔不在）→ 按 Tab", "COVER_END_MOVE_END"),
        ("⑥ 自然静置（揭幕段）→ 按 Tab 保存本轮", "SAVE"),
    ]
    C = [
        ("① 把笔放好在画面中", None),
        ("② 自然静置（遮挡前基线）→ 按 Tab", None),
        ("③ 现在用手遮住笔 → 遮好后按 Tab", "COVER_START"),
        ("④ 保持遮挡，手动一动但笔不要移 → 按 Tab", "MARK"),
        ("⑤ 移开手（笔应在原位）→ 按 Tab", "COVER_END"),
        ("⑥ 自然静置（揭幕段）→ 按 Tab 保存本轮", "SAVE"),
    ]
    return {"A": A, "B": B, "C": C}[proto]


def render(canvas, frame, state, cfg, show_help):
    th, lay = cfg["theme"], cfg["layout"]
    W, H = canvas.shape[1], canvas.shape[0]
    top, side, tl_h = lay["topbar_h"], lay["side_panel"], lay["timeline_h"]
    img = np.full_like(canvas, tuple(th["bg"]))

    cv2.rectangle(img, (0, 0), (W, top), tuple(th["panel"]), -1)
    img = put_text(img, f"Claire 实验台 v4  [{state['proto']}类]  {state['done'].get(state['proto'],0)}/{state['target']}轮", (14, 10), tuple(th["text"]), "l")
    rec = "实验进行中" if state["recording"] else ("暂停" if state["paused"] else "按 R 开始")
    col = tuple(th["rec"]) if state["recording"] else tuple(th["text_dim"])
    img = put_text(img, f"{rec}   帧 {state['frame_i']}   {state['clock']}   [Ctrl+S 保存]", (W - 520, 14), col, "m")

    vx, vy = 8, top + 6
    vw, vh = W - side - 24, H - top - tl_h - 18
    f = cv2.resize(frame, (vw, vh))
    img[vy:vy + vh, vx:vx + vw] = f
    cv2.rectangle(img, (vx, vy), (vx + vw, vy + vh), tuple(th["panel_border"]), 1)
    img = put_text(img, f"pan {state['pan']:+.1f}°  tilt {state['tilt']:+.1f}°", (vx + 10, vy + 8), tuple(th["accent"]), "m")

    # 引导横幅（视频区底部）
    if state["guide_text"]:
        bx, by, bw, bh = vx + 14, vy + vh - 96, vw - 28, 82
        overlay = img.copy()
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (10, 12, 18), -1)
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), tuple(th["accent2"]), 2)
        img = cv2.addWeighted(overlay, 0.82, img, 0.18, 0)
        img = put_text(img, state["guide_text"], (bx + 18, by + 14), tuple(th["text"]), "l")
        img = put_text(img, "按 [Tab] 确认本步" + ("（完成后自动保存）" if state.get("guide_last") else ""), (bx + 18, by + 52), tuple(th["accent2"]), "m")

    sx = W - side - 8
    img = panel(img, sx, top + 6, side, 120, th, "位姿 POSE")
    img = put_text(img, f"pan  {state['pan']:+7.2f}°", (sx + 14, top + 40), tuple(th["text"]), "m")
    img = panel(img, sx, top + 134, side, 108, th, "事件 EVENTS")
    yy = top + 166
    for e in state["events"][-6:]:
        img = put_text(img, e, (sx + 12, yy), tuple(th["text"]), "s")
        yy += 16

    ty = H - tl_h
    img = panel(img, 8, ty, W - 16, tl_h - 8, th, "时间线（蓝=可见 橙=遮挡 红=移物）")
    tw = W - 40
    n = max(1, state["frame_i"])
    for i, r in enumerate(state["row_phases"]):
        c = {"occluded": th["phase_occluded"], "external_motion": th["phase_external"]}.get(r, th["phase_visible"])
        x0 = 20 + int(i / n * tw); x1 = 20 + int((i + 1) / n * tw)
        cv2.rectangle(img, (x0, ty + 44), (max(x0 + 1, x1), ty + 56), tuple(c), -1)
    for ev in state["event_marks"]:
        x = 20 + int(ev[0] / n * tw)
        cv2.line(img, (x, ty + 34), (x, ty + 60), tuple(th["accent"]), 2)

    if show_help:
        img = put_text(img, "O=切换A/B/C  N×2=作废重来  R=开始  Tab=确认步骤  Ctrl+S=保存  P=暂停  1/2/3/4=手动标记  A/D/W/S/Z/X/C/V=转头  F=全屏",
                       (20, H - 18), tuple(th["text_dim"]), "s")
    return img


def save_run(state, rows, events, marks, args, cfg, run_id):
    out = DATA / run_id
    if (out / "index.csv").exists():
        print(f"[WARN] 已存在: {out}"); return False
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for r in rows:
        Path(r["_tmp"]).replace(out / r["file"])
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
        keys = [k for k in rows[0] if k != "_tmp"]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "_tmp"} for r in rows])
    if events:
        with (out / "events.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "label", "wall_time"])
            w.writeheader(); w.writerows(events)
    (out / "protocol.json").write_text(json.dumps({
        "run_id": run_id, "experiment": "bench_v4_guided", "protocol": args.protocol,
        "place": args.place, "object": args.object, "note": args.note,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out}  ({len(rows)} frames)")
    return True


def next_id(proto, start):
    n = start
    while (DATA / f"{proto}{n}").exists():
        n += 1
    return f"{proto}{n}", n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["A", "B", "C"], required=True)
    ap.add_argument("--place", default="desk")
    ap.add_argument("--object", default="pen")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", default="dshow")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--note", default="")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--start-num", type=int, default=1)
    ap.add_argument("--target", type=int, default=8, help="每类目标轮数（仅显示进度）")
    ap.add_argument("--windowed", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    th = cfg["theme"]
    step, step_big = cfg["control"]["step_deg"], cfg["control"]["step_deg_big"]
    fullscreen = cfg["layout"]["fullscreen"] and not args.windowed
    steps = guide_steps(args.protocol)
    auto_n = [args.start_num]

    tmp = DATA / "_bench_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera, {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    if not cap.isOpened():
        raise SystemExit("camera failed")
    head = HeadClient(args.port); head.connect()

    state = {"proto": args.protocol, "recording": False, "paused": False, "frame_i": 0,
             "pan": 0.0, "tilt": 0.0, "dpan": 0.0, "dtilt": 0.0, "events": [], "event_marks": [],
             "row_phases": [], "clock": "", "brightness": 0.0, "cam_fps": 0.0,
             "place": args.place, "object": args.object, "run_seq": 1,
             "guide_text": "", "guide_last": False, "guide_idx": -1, "done": {}, "target": args.target, "void_confirm": False}
    rows, events, marks = [], [], {}
    prev_pose, last_capture = None, 0.0
    t_rec0 = [None]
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
        state["events"].append(f"{now.strftime('%H:%M:%S')} {label} @{idx}")
        print(state["events"][-1], flush=True)

    def reset_buffer():
        rows.clear(); events.clear(); marks.clear()
        state["frame_i"] = 0; state["events"] = []; state["event_marks"] = []
        state["row_phases"] = []; state["guide_idx"] = -1
        state["guide_text"] = "按 R 开始本轮实验"; state["recording"] = False; state["paused"] = False
        t_rec0[0] = None

    def do_save(auto=True):
        if not rows:
            print("[WARN] buffer 空"); return
        rid, n = next_id(args.protocol, 1)
        if save_run(state, rows, events, marks, args, cfg, rid):
            auto_n[0] = n + 1
            state["done"][args.protocol] = state["done"].get(args.protocol, 0) + 1
            state["run_seq"] += 1
            if state["done"][args.protocol] >= args.target:
                print(f"[TARGET] {args.protocol} 类已够 {args.target} 轮，可按 O 切换下一类")
            reset_buffer()
            print(f"[NEXT] 下一轮 ID 将是 {args.protocol}{auto_n[0]}")

    def tab_confirm():
        if not state["recording"] or state["guide_idx"] < 0:
            return
        if state["guide_idx"] >= len(steps):
            do_save(); return
        text, ev = steps[state["guide_idx"]]
        if ev == "COVER_START":
            marks["cover_start"] = state["frame_i"]; log_event("COVER_START")
        elif ev == "COVER_END":
            marks["cover_end"] = state["frame_i"]; log_event("COVER_END")
        elif ev == "MOVE_START":
            marks["move_start"] = state["frame_i"]; log_event("MOVE_START")
        elif ev == "COVER_END_MOVE_END":
            marks["cover_end"] = state["frame_i"]; marks["move_end"] = state["frame_i"]
            log_event("COVER_END"); log_event("MOVE_END")
        elif ev == "MARK":
            log_event("MARK")
        elif ev == "SAVE":
            do_save(); return
        state["guide_idx"] += 1
        if state["guide_idx"] >= len(steps):
            do_save(); return
        nt, _ = steps[state["guide_idx"]]
        state["guide_text"] = nt
        state["guide_last"] = (state["guide_idx"] == len(steps) - 1)

    state["guide_text"] = "按 R 开始本轮实验"
    print(__doc__)
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            fps_est.append(t0)
            if len(fps_est) > 20: fps_est.pop(0)
            if len(fps_est) > 1:
                state["cam_fps"] = (len(fps_est) - 1) / max(1e-6, fps_est[-1] - fps_est[0])
            state["brightness"] = float(frame.mean())
            state["clock"] = datetime.now().strftime("%H:%M:%S")
            st = head.read_latest()
            if st is not None:
                state["dpan"] = st.pan - state["pan"] if prev_pose is not None else 0.0
                state["pan"], state["tilt"] = st.pan, st.tilt
                prev_pose = (st.pan, st.tilt)

            now = time.time()
            if state["recording"] and not state["paused"] and now - last_capture >= 1.0 / args.fps:
                last_capture = now
                if t_rec0[0] is None: t_rec0[0] = now
                i = state["frame_i"]
                fname = f"frames/{i:06d}.jpg"
                tmp_path = tmp / f"{time.time():.6f}_{i:06d}.jpg"
                cv2.imwrite(str(tmp_path), frame)
                wall = datetime.now().astimezone()
                rows.append({"run_id": "buffer", "experiment": "bench_v4", "condition": args.protocol,
                             "phase": "", "step": i, "wall_time": wall.isoformat(timespec="seconds"),
                             "hour": f"{wall.hour + wall.minute / 60:.3f}",
                             "pan": f"{state['pan']:.3f}", "tilt": f"{state['tilt']:.3f}",
                             "dpan": f"{state['dpan']:.3f}", "dtilt": f"{state['dtilt']:.3f}",
                             "file": fname, "place": args.place, "object": args.object,
                             "motion_source": "manual", "note": args.note, "_tmp": str(tmp_path)})
                state["row_phases"].append("visible")
                state["frame_i"] += 1

            disp = render(np.zeros((720, 1280, 3), np.uint8), frame, state, cfg, show_help=True)
            cv2.imshow(win, disp)
            k = cv2.waitKey(20)
            kk = k & 0xFF
            if kk not in (ord("n"), 0, 255) and state.get("void_confirm"):
                state["void_confirm"] = False
                if state["guide_text"].startswith("⚠"):
                    state["guide_text"] = "按 R 开始本轮实验" if not state["recording"] else steps[max(0, state["guide_idx"])][0]
            if kk == 27:
                if rows:
                    ans = input(">> 未保存数据，输入 y 保存退出，回车丢弃: ").strip().lower()
                    if ans == "y": do_save()
                break
            elif kk == ord("r") and not state["recording"]:
                reset_buffer()
                state["recording"] = True
                state["guide_idx"] = 0
                state["guide_text"] = steps[0][0]
                state["guide_last"] = (len(steps) == 1)
                log_event("REC_START")
            elif k == 9:  # Tab
                tab_confirm()
            elif k == 19:  # Ctrl+S
                do_save()
            elif kk == ord("p"):
                state["paused"] = not state["paused"]
            elif kk == ord("n"):
                if state.get("void_confirm"):
                    for r in rows:
                        try:
                            Path(r["_tmp"]).unlink(missing_ok=True)
                        except Exception:
                            pass
                    rows.clear(); events.clear(); marks.clear()
                    state["frame_i"] = 0; state["events"] = []; state["event_marks"] = []
                    state["row_phases"] = []; state["guide_idx"] = -1
                    state["recording"] = False; state["paused"] = False
                    state["void_confirm"] = False
                    state["guide_text"] = "本轮已作废。按 R 重新开始"
                    t_rec0[0] = None
                    print("[VOID] 本轮已作废，按 R 重来")
                else:
                    state["void_confirm"] = True
                    state["guide_text"] = "⚠ 再按一次 N 确认作废本轮（按其他键取消）"
            elif kk == ord("o") and not state["recording"]:
                nxt = {"A": "B", "B": "C", "C": "A"}[state["proto"]]
                state["proto"] = nxt
                args.protocol = nxt
                steps = guide_steps(nxt)
                state["guide_text"] = f"已切换到 {nxt} 类。按 R 开始"
                print(f"[PROTO] 切换到 {nxt} 类")
            elif kk == ord("a"):
                head.send_pose(np.clip(state["pan"] - step, PAN_MIN, PAN_MAX), state["tilt"])
            elif kk == ord("d"):
                head.send_pose(np.clip(state["pan"] + step, PAN_MIN, PAN_MAX), state["tilt"])
            elif kk == ord("w"):
                head.send_pose(state["pan"], np.clip(state["tilt"] + step, TILT_MIN, TILT_MAX))
            elif kk == ord("s"):
                head.send_pose(state["pan"], np.clip(state["tilt"] - step, TILT_MIN, TILT_MAX))
            elif kk == ord("z"):
                head.send_pose(np.clip(state["pan"] - step_big, PAN_MIN, PAN_MAX), state["tilt"])
            elif kk == ord("x"):
                head.send_pose(np.clip(state["pan"] + step_big, PAN_MIN, PAN_MAX), state["tilt"])
            elif kk == ord("c"):
                head.send_pose(state["pan"], np.clip(state["tilt"] + step_big, TILT_MIN, TILT_MAX))
            elif kk == ord("v"):
                head.send_pose(state["pan"], np.clip(state["tilt"] - step_big, TILT_MIN, TILT_MAX))
            elif kk == ord("1"):
                marks["cover_start"] = state["frame_i"]; log_event("COVER_START")
            elif kk == ord("2"):
                marks["cover_end"] = state["frame_i"]; log_event("COVER_END")
            elif kk == ord("3"):
                marks["move_start"] = state["frame_i"]; log_event("MOVE_START")
            elif kk == ord("4"):
                marks["move_end"] = state["frame_i"]; log_event("MOVE_END")
            elif kk == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        cap.release(); head.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
