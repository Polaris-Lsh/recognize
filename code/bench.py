r"""Claire 实验台 v5：原画采集、明确状态机、可配置实验设计。

运行：
  python code/bench.py --config code/bench_config.json
  启动后先在窗口里选择实验方案；--protocol 只决定选择器默认高亮项。

检查配置：
  python code/bench.py --config code/bench_config.json --list-protocols

主键位：
  R 开始；Tab/Space 确认步骤；P 暂停；Ctrl+S 保存；N 连按两次作废
  A/D/W/S 微调；方向键（或 Shift+WASD）大幅转头；Backspace 回中
  O 打开实验方案选择器；M 引导/自由模式；G 切换画面；E 实验设计；H 帮助；F 全屏

配置接口：提示词、步骤、事件、实验变量和测量均来自 bench_config.json。
图像始终以相机原始分辨率保存；缩放只发生在显示副本上。
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from devices.head_client import HeadClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"
CONFIG = ROOT / "code" / "bench_config.json"
APP_VERSION = "5.0"

DEFAULT_CONFIG = {
    "default_protocol": "A",
    "session": {"place": "desk", "object": "pen", "note": ""},
    "camera": {
        "width": 0, "height": 0, "fps": 0, "backend": "msmf", "buffer_size": 1,
        "record_fps": 10.0, "jpeg_quality": 100,
        "display_mode": "fit", "allow_upscale": False,
    },
    "theme": {
        "bg": [15, 18, 24], "panel": [28, 33, 43], "panel_alt": [35, 41, 53],
        "panel_border": [57, 66, 82], "accent": [72, 196, 255],
        "accent2": [255, 184, 77], "text": [238, 242, 248],
        "text_dim": [154, 165, 182], "rec": [255, 91, 91],
        "success": [79, 211, 154], "phase_visible": [210, 130, 55],
        "phase_occluded": [40, 150, 235], "phase_external": [70, 80, 220],
    },
    "layout": {
        "side_panel": 340, "timeline_h": 104, "topbar_h": 66,
        "fullscreen": True, "window_width": 1600, "window_height": 900,
    },
    "control": {
        "step_deg": 2.0, "step_deg_big": 10.0,
        "pan_min": -40.0, "pan_max": 40.0,
        "tilt_min": -20.0, "tilt_max": 30.0,
        "lookaway_deg": 12.0, "void_confirm_ms": 3000,
    },
    "design": {
        "title": "未命名实验", "question": "", "hypothesis": "",
        "independent_variable": "", "controlled_variables": [],
        "measures": [], "notes": "",
    },
    "protocols": {},
}

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=CONFIG):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("配置根节点必须是 JSON 对象")
    cfg = deep_merge(DEFAULT_CONFIG, raw)
    validate_config(cfg)
    cfg["_path"] = str(path.resolve())
    return cfg


def validate_config(cfg):
    camera = cfg.get("camera", {})
    if camera.get("width", 0) < 0 or camera.get("height", 0) < 0:
        raise ValueError("camera.width/height 必须 >= 0；0 表示使用相机原生设置")
    if not 0 < float(camera.get("record_fps", 0)) <= 60:
        raise ValueError("camera.record_fps 必须在 (0, 60] 内")
    if not 1 <= int(camera.get("jpeg_quality", 0)) <= 100:
        raise ValueError("camera.jpeg_quality 必须在 1–100 内")
    if camera.get("display_mode") not in {"fit", "actual", "fill"}:
        raise ValueError("camera.display_mode 只能是 fit / actual / fill")
    if camera.get("backend") not in {"msmf", "dshow", "any"}:
        raise ValueError("camera.backend 只能是 msmf / dshow / any")
    protocols = cfg.get("protocols")
    if not isinstance(protocols, dict) or not protocols:
        raise ValueError("protocols 至少需要一个协议")
    for proto, definition in protocols.items():
        if not proto or proto in {".", ".."} or "/" in proto or "\\" in proto:
            raise ValueError(f"协议 ID 无效: {proto!r}")
        steps = definition.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"协议 {proto} 缺少 steps")
        ids = set()
        for index, step in enumerate(steps, 1):
            if not isinstance(step, dict):
                raise ValueError(f"协议 {proto} 第 {index} 步必须是对象")
            for field in ("id", "title", "prompt"):
                if not str(step.get(field, "")).strip():
                    raise ValueError(f"协议 {proto} 第 {index} 步缺少 {field}")
            if step["id"] in ids:
                raise ValueError(f"协议 {proto} 的步骤 ID 重复: {step['id']}")
            ids.add(step["id"])
            events = step.get("events", [])
            if not isinstance(events, list) or not all(isinstance(e, str) and e for e in events):
                raise ValueError(f"协议 {proto}/{step['id']} 的 events 必须是字符串数组")
            actions = step.get("actions", [])
            unknown = set(actions) - {"lookaway", "relook"}
            if unknown:
                raise ValueError(f"协议 {proto}/{step['id']} 有未知 actions: {sorted(unknown)}")
    default = cfg.get("default_protocol")
    if default not in protocols:
        raise ValueError(f"default_protocol {default!r} 不在 protocols 中")


def guide_steps(proto, cfg=None):
    """公共实验设计接口：返回指定协议的步骤定义副本。"""
    cfg = cfg or load_config()
    return copy.deepcopy(cfg["protocols"][proto]["steps"])


def format_prompt(text, state):
    try:
        return str(text).format(place=state["place"], object=state["object"], protocol=state["proto"])
    except KeyError as exc:
        return f"[提示词含未知变量 {exc}] {text}"


def current_step(state):
    steps = state.get("steps", [])
    idx = state.get("guide_idx", -1)
    return steps[idx] if 0 <= idx < len(steps) else None


def phase_at(index, marks):
    """移物优先于遮挡，确保 B 类操纵段不会在时间线中丢失。"""
    ms, me = marks.get("move_start"), marks.get("move_end")
    if ms is not None and index >= ms and (me is None or index < me):
        return "external_motion"
    cs, ce = marks.get("cover_start"), marks.get("cover_end")
    if cs is not None and index >= cs and (ce is None or index < ce):
        return "occluded"
    return "visible"


class TextBatch:
    """每帧只做一次 BGR/PIL 转换，避免旧版每条文字都转换整张画布。"""

    SIZES = {"xs": 12, "s": 14, "m": 16, "l": 21, "xl": 29}

    def __init__(self, image):
        self.image = image
        self.items = []

    @staticmethod
    @lru_cache(maxsize=64)
    def font(size):
        if _HAS_PIL:
            for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    pass
        return None

    def add(self, text, xy, color, size="m", max_width=None):
        if text is None or text == "":
            return
        self.items.append((str(text), xy, tuple(color), size, max_width))

    @staticmethod
    @lru_cache(maxsize=2048)
    def wrap(text, size, max_width):
        font = TextBatch.font(size)
        if font is None or not max_width:
            return (text,)
        lines = []
        for source_line in text.splitlines() or [""]:
            line = ""
            for char in source_line:
                candidate = line + char
                if line and font.getlength(candidate) > max_width:
                    lines.append(line)
                    line = char
                else:
                    line = candidate
            lines.append(line)
        return tuple(lines)

    def finish(self):
        if _HAS_PIL and self.font(16) is not None:
            pil = Image.fromarray(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            for text, (x, y), color, size_name, max_width in self.items:
                px = self.SIZES.get(size_name, 16)
                font = self.font(px)
                lines = self.wrap(text, px, max_width)
                for line in lines:
                    draw.text((x, y), line, font=font, fill=tuple(color[::-1]))
                    y += px + 6
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        for text, (x, y), color, _, _ in self.items:
            cv2.putText(self.image, text, (x, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, color, 1, cv2.LINE_AA)
        return self.image


class FrameWriter:
    """后台写 JPEG，避免磁盘编码阻塞预览与云台响应。"""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-writer")
        self.pending = []

    def submit(self, frame, path, quality):
        snapshot = frame.copy()
        future = self.pool.submit(
            cv2.imwrite, str(path), snapshot, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        self.pending.append((future, Path(path)))

    def drain(self):
        errors = []
        for future, path in self.pending:
            try:
                if not future.result():
                    errors.append(f"写入失败: {path.name}")
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
        self.pending.clear()
        if errors:
            raise OSError("；".join(errors[:3]))

    def close(self):
        try:
            self.drain()
        except OSError as exc:
            print(f"[WARN] 后台写帧未完成: {exc}")
        self.pool.shutdown(wait=True)


def panel(img, x, y, w, h, theme, fill="panel"):
    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(theme[fill]), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(theme["panel_border"]), 1)


def place_frame(img, frame, viewport, mode="fit", allow_upscale=False):
    """将显示副本等比放入视口；原始 frame 不被修改。"""
    x, y, w, h = viewport
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh) if mode != "actual" else 1.0
    if mode == "fit" and not allow_upscale:
        scale = min(1.0, scale)
    scale = max(scale, 1e-6)
    if scale == 1.0 and (fw > w or fh > h):
        sx, sy = max(0, (fw - w) // 2), max(0, (fh - h) // 2)
        crop = frame[sy:sy + min(fh, h), sx:sx + min(fw, w)]
        oy, ox = y + (h - crop.shape[0]) // 2, x + (w - crop.shape[1]) // 2
        img[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        return {"scale": 1.0, "shown": (crop.shape[1], crop.shape[0]), "cropped": True}
    nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    shown = cv2.resize(frame, (nw, nh), interpolation=interpolation)
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    img[oy:oy + nh, ox:ox + nw] = shown
    return {"scale": scale, "shown": (nw, nh), "cropped": False}


def draw_selector(img, text, state, cfg, th):
    """可扩展的实验方案选择器；新增 JSON 协议会自动出现在这里。"""
    W, H = img.shape[1], img.shape[0]
    dim = np.zeros_like(img)
    img[:] = cv2.addWeighted(img, 0.28, dim, 0.72, 0)
    protocols = list(cfg["protocols"].items())
    width = min(1120, W - 60)
    max_height = min(760, H - 60)
    visible = min(5, len(protocols), max(1, (max_height - 205) // 100))
    height = min(max_height, 96 + visible * 97 + 62)
    x, y = (W - width) // 2, (H - height) // 2
    panel(img, x, y, width, height, th, "panel_alt")
    text.items.clear()
    text.add("选择实验方案", (x + 32, y + 22), th["text"], "xl")
    text.add(f"共 {len(protocols)} 个方案 · ↑/↓ 选择 · 数字键或 Enter 进入 · 也可直接点击",
             (x + 32, y + 62), th["text_dim"], "s")
    selected = int(np.clip(state.get("select_index", 0), 0, len(protocols) - 1))
    start = max(0, min(selected - visible // 2, len(protocols) - visible))
    state["selector_hits"] = []
    card_x, card_w = x + 28, width - 56
    card_h, card_gap = 88, 9
    for row, index in enumerate(range(start, start + visible)):
        proto, definition = protocols[index]
        card_y = y + 96 + row * (card_h + card_gap)
        chosen = index == selected
        cv2.rectangle(img, (card_x, card_y), (card_x + card_w, card_y + card_h),
                      tuple(th["panel"]), -1)
        cv2.rectangle(img, (card_x, card_y), (card_x + card_w, card_y + card_h),
                      tuple(th["accent"] if chosen else th["panel_border"]), 2 if chosen else 1)
        if chosen:
            cv2.rectangle(img, (card_x, card_y), (card_x + 5, card_y + card_h),
                          tuple(th["accent"]), -1)
        text.add(f"{index + 1:02d}", (card_x + 20, card_y + 16),
                 th["accent"] if chosen else th["text_dim"], "l")
        text.add(f"{proto} · {definition.get('name', '')}", (card_x + 78, card_y + 9),
                 th["text"], "l")
        group = definition.get("group") or cfg["design"].get("title", "")
        text.add(f"{group}  ·  {len(definition['steps'])} 步  ·  目标 {definition.get('target', 8)} 轮",
                 (card_x + 78, card_y + 40), th["text_dim"], "xs")
        description = str(definition.get("description", ""))
        if len(description) > 54:
            description = description[:53] + "…"
        text.add(description, (card_x + 78, card_y + 59), th["text_dim"], "xs")
        if chosen:
            text.add("ENTER 进入", (card_x + card_w - 126, card_y + 11), th["accent2"], "s")
        state["selector_hits"].append((card_x, card_y, card_w, card_h, index))
    text.add("启动后先选方案，主界面按 O 可重新打开；所有方案都来自 bench_config.json",
             (x + 32, y + height - 42), th["accent2"], "s", width - 64)


def render(canvas, frame, state, cfg):
    th, lay = cfg["theme"], cfg["layout"]
    W, H = canvas.shape[1], canvas.shape[0]
    top, bottom = lay["topbar_h"], lay["timeline_h"]
    side = min(lay["side_panel"], max(280, W // 3))
    img = np.full_like(canvas, tuple(th["bg"]))
    text = TextBatch(img)
    protocol = state["protocol_def"]
    steps = state["steps"]

    # 顶栏：只放当前任务和采集状态。
    panel(img, 0, 0, W, top, th)
    text.add("Claire 实验台", (18, 8), th["text"], "xl")
    text.add(f"V{APP_VERSION}  ·  原画采集", (20, 43), th["text_dim"], "xs")
    text.add(f"{state['proto']}  ·  {protocol.get('name', '')}", (235, 17), th["accent"], "l")
    if state["paused"]:
        status, status_color = "已暂停", th["accent2"]
    elif state["recording"]:
        status, status_color = "●  正在记录", th["rec"]
    else:
        status, status_color = "待开始", th["text_dim"]
    text.add(status, (max(450, W // 2 - 80), 17), status_color, "l")
    src_w, src_h = state.get("source_size", (0, 0))
    text.add(f"{src_w}×{src_h}  ·  预览 {state.get('cam_fps', 0):.1f} FPS",
             (W - 275, 12), th["text"], "m")
    done = state["done"].get(state["proto"], 0)
    text.add(f"本次会话完成 {done}/{state['target']} 轮", (W - 275, 39), th["text_dim"], "s")

    margin, gap = 16, 14
    vx, vy = margin, top + margin
    vw = W - side - margin * 3 - gap
    vh = H - top - bottom - margin * 2
    panel(img, vx, vy, vw, vh, th)
    inner = (vx + 2, vy + 2, vw - 4, vh - 4)
    view_info = place_frame(img, frame, inner, state["view_mode"], cfg["camera"]["allow_upscale"])
    mode_names = {"fit": "等比适配·不放大", "actual": "原画 1:1", "fill": "等比填满"}
    cv2.rectangle(img, (vx + 12, vy + 12), (vx + 330, vy + 46), tuple(th["panel_alt"]), -1)
    text.add(f"{mode_names[state['view_mode']]}  ·  G 切换", (vx + 24, vy + 19), th["text"], "s")
    pose_label = f"PAN {state['pan']:+.1f}°   TILT {state['tilt']:+.1f}°"
    text.add(pose_label, (vx + 14, vy + vh - 35), th["text"], "m")
    if view_info["cropped"]:
        text.add("原画大于视口：当前居中裁剪显示，保存仍完整", (vx + 14, vy + 54), th["accent2"], "s")

    # 右侧：步骤、设计摘要、位姿/采集、事件。
    sx = vx + vw + gap
    available = vh
    guide_h = int(np.clip(available * 0.34, 178, 238))
    design_h = 132 if available >= 590 else 100
    pose_h = 118
    events_h = max(0, available - guide_h - design_h - pose_h - gap * 3)
    sy = vy
    panel(img, sx, sy, side, guide_h, th, "panel_alt")
    step = current_step(state)
    if state["recording"] and state["guided"] and step:
        text.add(f"步骤 {state['guide_idx'] + 1}/{len(steps)}", (sx + 16, sy + 12), th["accent"], "s")
        text.add(step["title"], (sx + 16, sy + 38), th["text"], "l", side - 32)
        prompt = format_prompt(step["prompt"], state)
        text.add(prompt, (sx + 16, sy + 76), th["text"], "m", side - 32)
        footer = "已暂停，按 P 继续" if state["paused"] else "Tab / Space  确认本步"
        if step.get("save"):
            footer += "并保存"
        text.add(footer, (sx + 16, sy + guide_h - 30), th["accent2"], "s")
    elif state["recording"]:
        text.add("自由记录模式", (sx + 16, sy + 14), th["accent"], "l")
        text.add("1/2 遮挡起止 · 3/4 移物起止\n0 自定义 MARK · M 返回引导",
                 (sx + 16, sy + 58), th["text"], "m", side - 32)
        text.add("Ctrl+S 结束并保存", (sx + 16, sy + guide_h - 30), th["accent2"], "s")
    else:
        text.add("准备开始", (sx + 16, sy + 14), th["accent"], "l")
        text.add(protocol.get("description", ""), (sx + 16, sy + 58), th["text"], "m", side - 32)
        text.add("R 开始记录  ·  O 选择实验方案", (sx + 16, sy + guide_h - 30), th["accent2"], "s")

    sy += guide_h + gap
    panel(img, sx, sy, side, design_h, th)
    design = state.get("design", cfg["design"])
    text.add(f"实验设计  ·  {design.get('title', '')}", (sx + 16, sy + 11), th["accent"], "s", side - 32)
    if design_h >= 120:
        text.add(design.get("question", ""), (sx + 16, sy + 40), th["text"], "s", side - 32)
    text.add("E 查看问题 / 变量 / 指标 / 配置接口", (sx + 16, sy + design_h - 27), th["text_dim"], "xs")

    sy += design_h + gap
    panel(img, sx, sy, side, pose_h, th)
    text.add("位姿与采集", (sx + 16, sy + 10), th["accent"], "s")
    text.add(f"实际  {state['pan']:+7.2f}°  {state['tilt']:+7.2f}°", (sx + 16, sy + 39), th["text"], "m")
    text.add(f"目标  {state['target_pan']:+7.2f}°  {state['target_tilt']:+7.2f}°", (sx + 16, sy + 65), th["text_dim"], "s")
    text.add(f"已存 {state['frame_i']} 帧 @ {state['record_fps']:g}/s", (sx + 16, sy + 91), th["text_dim"], "s")

    sy += pose_h + gap
    if events_h >= 64:
        panel(img, sx, sy, side, events_h, th)
        text.add("最近事件", (sx + 16, sy + 10), th["accent"], "s")
        yy = sy + 38
        for event in state["events"][-max(1, (events_h - 48) // 22):]:
            text.add(event, (sx + 16, yy), th["text_dim"], "xs", side - 32)
            yy += 22
        if not state["events"]:
            text.add("尚无事件", (sx + 16, yy), th["text_dim"], "s")

    # 时间线直接从 marks 计算，显示与最终 CSV 使用同一相位逻辑。
    ty = H - bottom + 4
    th_height = bottom - 20
    panel(img, margin, ty, W - margin * 2, th_height, th)
    text.add("时间线", (margin + 14, ty + 9), th["accent"], "s")
    text.add("蓝 可见   橙 遮挡   红 移物", (margin + 90, ty + 10), th["text_dim"], "xs")
    bar_x, bar_y, bar_w = margin + 16, ty + 39, W - margin * 2 - 32
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + 15), tuple(th["panel_alt"]), -1)
    n = max(1, state["frame_i"])
    for i in range(state["frame_i"]):
        phase = phase_at(i, state["marks"])
        color_key = {"occluded": "phase_occluded", "external_motion": "phase_external"}.get(phase, "phase_visible")
        color = th[color_key]
        x0 = bar_x + int(i / n * bar_w)
        x1 = bar_x + int((i + 1) / n * bar_w)
        cv2.rectangle(img, (x0, bar_y), (max(x0 + 1, x1), bar_y + 15), tuple(color), -1)
    for index, _ in state["event_marks"]:
        x = bar_x + int(index / n * bar_w)
        cv2.line(img, (x, bar_y - 5), (min(x, bar_x + bar_w), bar_y + 20), tuple(th["text"]), 1)
    text.add("Tab/Space 下一步 · P 暂停 · A/D/W/S 微调 · 方向键 大幅 · G 画面 · E 设计 · H 帮助",
             (margin + 14, ty + 65), th["text_dim"], "xs")

    if state.get("selection_open"):
        draw_selector(img, text, state, cfg, th)
    elif state.get("show_help"):
        draw_help(img, text, state, th)
    elif state.get("show_design"):
        draw_design(img, text, state, cfg, th)
    elif state.get("exit_confirm"):
        draw_exit(img, text, state, th)

    toast = state.get("toast", "")
    if toast and not state.get("selection_open") and time.monotonic() < state.get("toast_until", 0):
        box_w = min(W - 80, max(480, len(toast) * 16))
        bx, by = (W - box_w) // 2, H - bottom - 58
        panel(img, bx, by, box_w, 42, th, "panel_alt")
        text.add(toast, (bx + 16, by + 10), th["accent2"], "m", box_w - 32)
    return text.finish()


def overlay_base(img, text, th, width, height, title):
    W, H = img.shape[1], img.shape[0]
    dim = np.zeros_like(img)
    img[:] = cv2.addWeighted(img, 0.35, dim, 0.65, 0)
    width, height = min(width, W - 50), min(height, H - 50)
    x, y = (W - width) // 2, (H - height) // 2
    panel(img, x, y, width, height, th, "panel_alt")
    text.items.clear()
    text.add(title, (x + 28, y + 20), th["text"], "xl")
    return x, y, width, height


def draw_help(img, text, state, th):
    x, y, w, h = overlay_base(img, text, th, 900, 590, "操控与状态")
    left = [
        "R                 空闲时开始新一轮",
        "Tab / Space       确认当前步骤；末步自动保存",
        "P                 暂停 / 继续（暂停时不可打标）",
        "Ctrl+S            保存；未完成轮次需再按一次",
        "N × 2             3 秒内连按两次，作废本轮",
        "O                 打开实验方案选择器（也可点击卡片）",
        "M                 引导 / 自由记录模式",
        "1 / 2             遮挡开始 / 结束",
        "3 / 4             移物开始 / 结束；0 = MARK",
    ]
    right = [
        "A / D             pan −/+ 小步",
        "W / S             tilt +/− 小步",
        "方向键             四方向大步（Shift+WASD 同效）",
        "Z/X/C/V           旧版大幅转头键，继续兼容",
        "Backspace         云台回中 (0, 0)",
        "G                 适配 / 原画 1:1 / 填满",
        "E                 实验设计与配置接口",
        "F                 全屏；H 关闭帮助",
        "Esc               退出；有数据时窗内确认",
    ]
    for i, line in enumerate(left):
        text.add(line, (x + 30, y + 88 + i * 39), th["text"], "m")
    for i, line in enumerate(right):
        text.add(line, (x + w // 2 + 8, y + 88 + i * 39), th["text"], "m")
    text.add("安全逻辑：暂停禁止确认与打标；协议仅空闲可切；未保存退出需明确选择。",
             (x + 30, y + h - 72), th["accent2"], "m", w - 60)
    text.add("H / Esc 关闭", (x + 30, y + h - 38), th["text_dim"], "s")


def draw_design(img, text, state, cfg, th):
    x, y, w, h = overlay_base(img, text, th, 1020, 700, "实验设计接口")
    design = state.get("design", cfg["design"])
    fields = [
        ("研究问题", design.get("question", "")),
        ("可证伪假设", design.get("hypothesis", "")),
        ("自变量", design.get("independent_variable", "")),
        ("控制变量", "；".join(design.get("controlled_variables", []))),
        ("测量指标", "；".join(design.get("measures", []))),
        ("实验纪律", design.get("notes", "")),
    ]
    yy = y + 78
    for label, value in fields:
        text.add(label, (x + 30, yy), th["accent"], "m")
        lines = text.wrap(str(value), text.SIZES["m"], w - 220)
        text.add(str(value), (x + 180, yy), th["text"], "m", w - 220)
        yy += max(48, len(lines) * 22 + 18)
        if yy > y + h - 130:
            break
    text.add(f"当前协议：{state['proto']} · {state['protocol_def'].get('name', '')} · {len(state['steps'])} 步",
             (x + 30, y + h - 102), th["accent2"], "m")
    text.add(f"编辑配置：{cfg['_path']}", (x + 30, y + h - 70), th["text_dim"], "s", w - 60)
    text.add("改完重启生效；也可 --config 指定其他 JSON。E / Esc 关闭",
             (x + 30, y + h - 38), th["text_dim"], "s")


def draw_exit(img, text, state, th):
    x, y, w, h = overlay_base(img, text, th, 720, 280, "退出实验台")
    text.add(f"本轮有 {state['frame_i']} 帧尚未保存。请选择如何处理：",
             (x + 30, y + 88), th["text"], "l", w - 60)
    text.add("Y  保存并退出（未完成步骤会标记为未完成）", (x + 30, y + 145), th["success"], "m")
    text.add("N  丢弃本轮临时帧并退出", (x + 30, y + 180), th["rec"], "m")
    text.add("Esc  取消退出，返回实验台", (x + 30, y + 215), th["text_dim"], "m")


def save_run(state, rows, events, marks, args, cfg, run_id, complete=False):
    """原子式保存新 run；已有数据永不覆盖。"""
    if not rows:
        return False
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("run-id 只能是单级目录名，不能包含路径")
    out = DATA / run_id
    if out.exists() or (out / "index.csv").exists():
        print(f"[WARN] 已存在: {out}")
        return False
    staging = DATA / "_bench_tmp" / f"save_{run_id}_{time.time_ns()}"
    (staging / "frames").mkdir(parents=True, exist_ok=False)
    moved = []
    try:
        for row in rows:
            source = Path(row["_tmp"])
            destination = staging / row["file"]
            source.replace(destination)
            moved.append((source, destination))
        final_rows = []
        for row in rows:
            item = {k: v for k, v in row.items() if k != "_tmp"}
            item["run_id"] = run_id
            item["phase"] = phase_at(int(item["step"]), marks)
            final_rows.append(item)
        with (staging / "index.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(final_rows[0]))
            writer.writeheader()
            writer.writerows(final_rows)
        with (staging / "events.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", "label", "wall_time"])
            writer.writeheader()
            writer.writerows(events)
        protocol_def = cfg["protocols"][state["proto"]]
        metadata = {
            "run_id": run_id,
            "experiment": "bench_v5_guided" if state["guided"] else "bench_v5_free",
            "app_version": APP_VERSION,
            "protocol": state["proto"],
            "protocol_name": protocol_def.get("name", ""),
            "place": state["place"], "object": state["object"], "note": args.note,
            "relook": args.relook,
            "guided_complete": bool(complete),
            "created_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "capture": {
                "source_width": state["source_size"][0],
                "source_height": state["source_size"][1],
                "record_fps": state["record_fps"],
                "jpeg_quality": cfg["camera"]["jpeg_quality"],
                "camera_index": args.camera,
                "backend": args.backend,
                "native_resolution": True,
                "driver_default_resolution": not cfg["camera"]["width"] and not cfg["camera"]["height"],
                "requested_width": cfg["camera"]["width"],
                "requested_height": cfg["camera"]["height"],
                "resized_before_save": False,
            },
            "design": state.get("design", cfg["design"]),
            "protocol_definition": protocol_def,
            "config_path": cfg["_path"],
        }
        (staging / "protocol.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(out)
    except Exception:
        for source, destination in reversed(moved):
            if destination.exists() and not source.exists():
                destination.replace(source)
        raise
    print(f"[SAVED] {out}  ({len(rows)} frames, complete={complete})")
    return True


def next_id(proto, start):
    number = start
    archive = ROOT / "data" / "_archive" / "invalid_runs"
    while ((DATA / f"{proto}{number}").exists()
           or (archive / f"{proto}{number}").exists()
           or (archive / f"invalid_{proto}{number}").exists()):
        number += 1
    return f"{proto}{number}", number


def open_camera(args, cfg):
    backends = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    cap = cv2.VideoCapture(args.camera, backends[args.backend])
    camera = cfg["camera"]
    width, height = camera["width"], camera["height"]
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if camera.get("fps", 0) > 0:
        cap.set(cv2.CAP_PROP_FPS, camera["fps"])
    if camera.get("buffer_size", 0) > 0:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, camera["buffer_size"])
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"相机 {args.camera} 打开失败；请关闭占用相机的应用，或修改 --camera/--backend")
    return cap


def build_parser(cfg):
    parser = argparse.ArgumentParser(description="Claire 实验台 v5")
    parser.add_argument("--config", default=cfg["_path"], help="实验设计 JSON")
    parser.add_argument("--protocol", default=cfg["default_protocol"])
    parser.add_argument("--run-id", help="第一轮自定义 run-id；之后恢复自动编号")
    parser.add_argument("--place", default=cfg["session"]["place"])
    parser.add_argument("--object", default=cfg["session"]["object"])
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--backend", choices=["dshow", "msmf", "any"], default=cfg["camera"]["backend"])
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--note", default=cfg["session"]["note"])
    parser.add_argument("--fps", type=float, default=cfg["camera"]["record_fps"], help="保存帧率，不影响显示帧率")
    parser.add_argument("--width", type=int, help="采集宽度；缺省读取配置，0=相机原生")
    parser.add_argument("--height", type=int, help="采集高度；缺省读取配置，0=相机原生")
    parser.add_argument("--start-num", type=int, default=1)
    parser.add_argument("--target", type=int, help="覆盖每类目标轮数")
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--view", choices=["fit", "actual", "fill"], default=cfg["camera"]["display_mode"])
    parser.add_argument("--relook", action="store_true", help="遮挡时自动转走，揭幕时回原视角")
    parser.add_argument("--list-protocols", action="store_true", help="不启动硬件，列出实验设计")
    parser.add_argument("--validate-config", action="store_true", help="只验证配置，不启动硬件")
    return parser


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(CONFIG))
    known, _ = bootstrap.parse_known_args()
    try:
        cfg = load_config(known.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"实验配置错误：{exc}") from exc
    parser = build_parser(cfg)
    args = parser.parse_args()
    if args.protocol not in cfg["protocols"]:
        parser.error(f"--protocol 必须是 {list(cfg['protocols'])} 之一")
    if args.width is not None:
        cfg["camera"]["width"] = args.width
    if args.height is not None:
        cfg["camera"]["height"] = args.height
    if not 0 < args.fps <= 60:
        parser.error("--fps 必须在 (0, 60] 内")
    if args.start_num < 1 or (args.target is not None and args.target < 1):
        parser.error("--start-num 和 --target 必须 >= 1")
    if args.run_id and (args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id):
        parser.error("--run-id 只能是单级目录名，不能包含路径")
    cfg["camera"]["record_fps"] = args.fps
    validate_config(cfg)
    if args.list_protocols or args.validate_config:
        print(f"配置有效：{cfg['_path']}")
        print(f"实验：{cfg['design'].get('title', '')}")
        print(f"问题：{cfg['design'].get('question', '')}")
        for proto, definition in cfg["protocols"].items():
            print(f"\n[{proto}] {definition.get('name', '')} · {len(definition['steps'])} 步 · 目标 {definition.get('target', 8)} 轮")
            print(definition.get("description", ""))
            if args.list_protocols:
                for index, step in enumerate(definition["steps"], 1):
                    events = ", ".join(step.get("events", [])) or "-"
                    print(f"  {index}. {step['id']}: {step['title']}  events={events}  save={bool(step.get('save'))}")
        return

    control = cfg["control"]
    steps = guide_steps(args.protocol, cfg)
    evidence = None
    if args.relook:
        from relook import OnlineEvidence
        evidence = OnlineEvidence(ROOT / "data/results/E2.1/m1_gate_causal_v5.pt")
    relook_anchor = [None]
    tmp = DATA / "_bench_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cap = open_camera(args, cfg)
    head = HeadClient(args.port)
    try:
        head.connect()
    except Exception as exc:
        cap.release()
        raise SystemExit(f"云台 {args.port} 连接失败：{exc}") from exc

    protocol_ids = list(cfg["protocols"])
    initial_proto = args.protocol
    state = {
        "proto": initial_proto, "protocol_def": cfg["protocols"][initial_proto], "steps": steps,
        "design": cfg["protocols"][initial_proto].get("design", cfg["design"]),
        "recording": False, "paused": False, "guided": True, "frame_i": 0,
        "pan": 0.0, "tilt": 0.0, "target_pan": 0.0, "target_tilt": 0.0,
        "events": [], "event_marks": [], "marks": {}, "done": {},
        "target": args.target or cfg["protocols"][initial_proto].get("target", 8),
        "place": args.place, "object": args.object, "guide_idx": -1,
        "source_size": (0, 0), "cam_fps": 0.0, "record_fps": args.fps,
        "view_mode": args.view, "show_help": False, "show_design": False,
        "exit_confirm": False, "toast": "", "toast_until": 0.0,
        "selection_open": True, "select_index": protocol_ids.index(initial_proto),
        "selector_hits": [],
    }
    rows, events, marks = [], [], {}
    state["marks"] = marks
    writer = FrameWriter()
    last_capture = 0.0
    previous_capture_pose = [None]
    next_numbers = {initial_proto: args.start_num}
    requested_run_id = [args.run_id]
    void_armed_until = [0.0]
    save_armed_until = [0.0]
    fps_est = []
    mouse_state = {"x": -1, "y": -1, "click": False}
    win = "Claire bench v5"
    fullscreen = cfg["layout"]["fullscreen"] and not args.windowed
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, cfg["layout"]["window_width"], cfg["layout"]["window_height"])
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def on_mouse(event, x, y, _flags, _param):
        mouse_state["x"], mouse_state["y"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_state["click"] = True

    cv2.setMouseCallback(win, on_mouse)

    def toast(message, seconds=2.5):
        state["toast"] = message
        state["toast_until"] = time.monotonic() + seconds
        print(f"[UI] {message}", flush=True)

    def sync_rows():
        state["marks"] = marks

    def log_event(label):
        if not state["recording"] or state["paused"]:
            toast("请先开始记录；暂停时不能打标")
            return False
        index = state["frame_i"]
        now = datetime.now().astimezone()
        events.append({"step": index, "label": label, "wall_time": now.isoformat(timespec="milliseconds")})
        state["event_marks"].append((index, label))
        state["events"].append(f"{now.strftime('%H:%M:%S')}  {label}  @{index}")
        print(state["events"][-1], flush=True)
        return True

    def send_pose(pan, tilt):
        pan = float(np.clip(pan, control["pan_min"], control["pan_max"]))
        tilt = float(np.clip(tilt, control["tilt_min"], control["tilt_max"]))
        state["target_pan"], state["target_tilt"] = pan, tilt
        head.send_pose(pan, tilt)

    def move_head(dpan, dtilt):
        send_pose(state["target_pan"] + dpan, state["target_tilt"] + dtilt)

    def auto_lookaway():
        if not args.relook:
            return
        pan, tilt = state["pan"], state["tilt"]
        relook_anchor[0] = (pan, tilt)
        amount = control["lookaway_deg"]
        away_pan = pan + amount if pan <= control["pan_max"] - amount else pan - amount
        send_pose(away_pan, tilt)
        log_event("AUTO_LOOKAWAY")

    def auto_relook():
        if args.relook and relook_anchor[0] is not None:
            send_pose(*relook_anchor[0])
            log_event("AUTO_RELOOK")
            relook_anchor[0] = None

    def apply_event(label):
        if label == "SAVE":
            return
        if not log_event(label):
            return
        if label == "COVER_START":
            marks["cover_start"] = state["frame_i"]
        elif label == "COVER_END":
            marks["cover_end"] = state["frame_i"]
        elif label == "MOVE_START":
            marks["move_start"] = state["frame_i"]
        elif label == "MOVE_END":
            marks["move_end"] = state["frame_i"]
        elif label == "COVER_END_MOVE_END":
            marks["cover_end"] = marks["move_end"] = state["frame_i"]
        sync_rows()

    def discard_buffer():
        try:
            writer.drain()
        except OSError as exc:
            print(f"[WARN] 丢弃前写帧未完成: {exc}")
        for row in rows:
            try:
                Path(row["_tmp"]).unlink(missing_ok=True)
            except OSError as exc:
                print(f"[WARN] 临时帧清理失败: {exc}")
        rows.clear()
        events.clear()
        marks.clear()

    def reset_buffer(message="按 R 开始本轮实验"):
        rows.clear()
        events.clear()
        marks.clear()
        state["frame_i"] = 0
        state["events"] = []
        state["event_marks"] = []
        state["marks"] = marks
        state["guide_idx"] = -1
        state["recording"] = False
        state["paused"] = False
        state["guided"] = True
        t_rec0[0] = None
        previous_capture_pose[0] = None
        relook_anchor[0] = None
        void_armed_until[0] = 0.0
        save_armed_until[0] = 0.0
        if message:
            state["toast"] = message
            state["toast_until"] = time.monotonic() + 2.0

    t_rec0 = [None]

    def do_save(complete=False, force=False):
        if not rows:
            toast("没有可保存的帧")
            return False
        if state["guided"] and not complete and not force and time.monotonic() > save_armed_until[0]:
            save_armed_until[0] = time.monotonic() + 4.0
            toast("步骤尚未完成；4 秒内再按 Ctrl+S 可保存为未完成轮次", 4.0)
            return False
        try:
            writer.drain()
        except OSError as exc:
            toast(f"后台写帧失败：{exc}", 5.0)
            return False
        custom_id = bool(requested_run_id[0])
        if custom_id:
            run_id = requested_run_id[0]
        else:
            run_id, number = next_id(state["proto"], next_numbers.get(state["proto"], args.start_num))
            next_numbers[state["proto"]] = number
        try:
            saved = save_run(state, rows, events, marks, args, cfg, run_id, complete)
        except (OSError, ValueError) as exc:
            toast(f"保存失败：{exc}", 5.0)
            return False
        if not saved:
            toast(f"保存失败：{run_id} 已存在，请更换 --run-id", 5.0)
            return False
        requested_run_id[0] = None
        if not custom_id:
            next_numbers[state["proto"]] += 1
        state["done"][state["proto"]] = state["done"].get(state["proto"], 0) + 1
        last_message = f"已保存 {run_id} · {len(rows)} 帧"
        reset_buffer("")
        toast(last_message + (" · 已完成" if complete else " · 未完成"), 4.0)
        return True

    def start_run():
        reset_buffer("")
        state["recording"] = True
        state["guide_idx"] = 0
        t_rec0[0] = time.monotonic()
        log_event("REC_START")
        toast(f"{state['proto']} 类开始：{state['steps'][0]['title']}")

    def tab_confirm():
        if not state["recording"]:
            toast("先按 R 开始本轮")
            return
        if state["paused"]:
            toast("已暂停；按 P 继续后再确认")
            return
        if not state["guided"]:
            log_event("MARK")
            return
        step = current_step(state)
        if step is None:
            return
        for label in step.get("events", []):
            apply_event(label)
        for action in step.get("actions", []):
            if action == "lookaway":
                auto_lookaway()
            elif action == "relook":
                auto_relook()
        if step.get("save") or "SAVE" in step.get("events", []):
            do_save(complete=True, force=True)
            return
        state["guide_idx"] += 1
        next_step = current_step(state)
        if next_step:
            toast(f"下一步：{next_step['title']}", 1.6)

    def activate_protocol(proto):
        state["proto"] = proto
        state["protocol_def"] = cfg["protocols"][proto]
        state["steps"] = guide_steps(proto, cfg)
        state["design"] = state["protocol_def"].get("design", cfg["design"])
        state["target"] = args.target or state["protocol_def"].get("target", 8)
        state["select_index"] = protocol_ids.index(proto)
        state["selection_open"] = False
        args.protocol = proto
        next_numbers.setdefault(proto, args.start_num)
        toast(f"已选择 {proto} · {state['protocol_def'].get('name', '')}；按 R 开始")

    def open_selector():
        if state["recording"] or rows:
            toast("请先完成或作废本轮，再切换实验方案")
            return
        state["select_index"] = protocol_ids.index(state["proto"])
        state["selection_open"] = True

    def cycle_view():
        modes = ["fit", "actual", "fill"]
        state["view_mode"] = modes[(modes.index(state["view_mode"]) + 1) % len(modes)]
        toast({"fit": "等比适配，不放大", "actual": "原画 1:1；超出视口时居中裁剪", "fill": "等比填满，可能放大"}[state["view_mode"]])

    print(__doc__)
    print(f"配置：{cfg['_path']}")
    print("提示：相机 width/height=0 表示不强制分辨率；G 可切换原画 1:1。")
    try:
        while True:
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                toast("相机读取失败", 5.0)
                break
            state["source_size"] = (frame.shape[1], frame.shape[0])
            fps_est.append(loop_start)
            if len(fps_est) > 30:
                fps_est.pop(0)
            if len(fps_est) > 1:
                state["cam_fps"] = (len(fps_est) - 1) / max(1e-6, fps_est[-1] - fps_est[0])
            p_occluded = evidence.observe(frame) if evidence is not None else None
            head_status = head.read_latest()
            if head_status is not None:
                state["pan"], state["tilt"] = head_status.pan, head_status.tilt

            now = time.monotonic()
            if state["recording"] and not state["paused"] and now - last_capture >= 1.0 / args.fps:
                last_capture = now
                index = state["frame_i"]
                filename = f"frames/{index:06d}.jpg"
                tmp_path = tmp / f"{time.time_ns()}_{index:06d}.jpg"
                writer.submit(frame, tmp_path, cfg["camera"]["jpeg_quality"])
                wall = datetime.now().astimezone()
                pose = (state["pan"], state["tilt"])
                if previous_capture_pose[0] is None:
                    dpan = dtilt = 0.0
                else:
                    dpan = pose[0] - previous_capture_pose[0][0]
                    dtilt = pose[1] - previous_capture_pose[0][1]
                previous_capture_pose[0] = pose
                rows.append({
                    "run_id": "buffer", "experiment": "bench_v5", "condition": state["proto"],
                    "phase": phase_at(index, marks), "step": index,
                    "timestamp_ms": int(wall.timestamp() * 1000),
                    "wall_time": wall.isoformat(timespec="milliseconds"),
                    "hour": f"{wall.hour + wall.minute / 60:.3f}",
                    "pan": f"{pose[0]:.3f}", "tilt": f"{pose[1]:.3f}",
                    "dpan": f"{dpan:.3f}", "dtilt": f"{dtilt:.3f}",
                    "file": filename, "width": frame.shape[1], "height": frame.shape[0],
                    "place": state["place"], "object": state["object"],
                    "motion_source": "manual", "note": args.note,
                    "p_occluded": "" if p_occluded is None else f"{p_occluded:.6f}",
                    "_tmp": str(tmp_path),
                })
                state["frame_i"] += 1

            # 根据实际窗口尺寸渲染，避免固定 1280×720 再被系统拉伸。
            rect = cv2.getWindowImageRect(win)
            if rect[2] >= 1000 and rect[3] >= 640:
                canvas_w, canvas_h = rect[2], rect[3]
            else:
                canvas_w = cfg["layout"]["window_width"]
                canvas_h = cfg["layout"]["window_height"]
            display = render(np.zeros((canvas_h, canvas_w, 3), np.uint8), frame, state, cfg)
            cv2.imshow(win, display)
            key = cv2.waitKeyEx(1)
            if mouse_state["click"]:
                mouse_state["click"] = False
                if state["selection_open"]:
                    for hx, hy, hw, hh, index in state.get("selector_hits", []):
                        if hx <= mouse_state["x"] <= hx + hw and hy <= mouse_state["y"] <= hy + hh:
                            activate_protocol(protocol_ids[index])
                            break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                if rows:
                    do_save(complete=False, force=True)
                break
            if key == -1:
                continue

            k = key & 0xFF
            if state["selection_open"]:
                if key == 27:
                    state["selection_open"] = False
                elif key in (2490368, 65362):
                    state["select_index"] = (state["select_index"] - 1) % len(protocol_ids)
                elif key in (2621440, 65364):
                    state["select_index"] = (state["select_index"] + 1) % len(protocol_ids)
                elif key in (9, 10, 13, 32):
                    activate_protocol(protocol_ids[state["select_index"]])
                elif ord("1") <= k <= ord("9"):
                    index = k - ord("1")
                    if index < len(protocol_ids):
                        activate_protocol(protocol_ids[index])
                continue
            if state["exit_confirm"]:
                if k == 27:
                    state["exit_confirm"] = False
                    toast("已取消退出")
                elif k in (ord("y"), ord("Y")):
                    if do_save(complete=False, force=True):
                        break
                    state["exit_confirm"] = False
                elif k in (ord("n"), ord("N")):
                    discard_buffer()
                    break
                continue
            if (state["show_help"] or state["show_design"]) and key != 27 and k not in (ord("h"), ord("H"), ord("e"), ord("E")):
                continue

            # 弹层已优先处理；方向键必须先于低 8 位 ASCII 解析。
            if key in (2424832, 65361):
                move_head(-control["step_deg_big"], 0)
                continue
            if key in (2555904, 65363):
                move_head(control["step_deg_big"], 0)
                continue
            if key in (2490368, 65362):
                move_head(0, control["step_deg_big"])
                continue
            if key in (2621440, 65364):
                move_head(0, -control["step_deg_big"])
                continue

            if key == 27:
                if state["show_help"] or state["show_design"]:
                    state["show_help"] = state["show_design"] = False
                elif rows:
                    state["exit_confirm"] = True
                else:
                    break
            elif key == 9 or k == 32:
                tab_confirm()
            elif key == 19:
                do_save()
            elif k in (ord("r"), ord("R")) and not state["recording"]:
                start_run()
            elif k in (ord("p"), ord("P")) and state["recording"]:
                if state["paused"]:
                    state["paused"] = False
                    log_event("RESUME")
                    toast("继续记录")
                else:
                    log_event("PAUSE")
                    state["paused"] = True
                    toast("已暂停：不采帧、不可打标")
            elif k in (ord("n"), ord("N")):
                if not rows and not state["recording"]:
                    toast("当前没有可作废的轮次")
                elif time.monotonic() <= void_armed_until[0]:
                    discard_buffer()
                    reset_buffer("")
                    toast("本轮已作废；按 R 重新开始")
                else:
                    void_armed_until[0] = time.monotonic() + control["void_confirm_ms"] / 1000
                    toast("再按一次 N 确认作废；其他操作不会自动执行作废", 3.0)
            elif k in (ord("o"), ord("O")) and not state["recording"] and not rows:
                open_selector()
            elif k in (ord("m"), ord("M")) and state["recording"]:
                state["guided"] = not state["guided"]
                toast("引导模式" if state["guided"] else "自由记录：1/2/3/4 打标，Ctrl+S 保存")
            elif k in (ord("e"), ord("E")):
                state["show_design"] = not state["show_design"]
                state["show_help"] = False
            elif k in (ord("h"), ord("H")):
                state["show_help"] = not state["show_help"]
                state["show_design"] = False
            elif k in (ord("g"), ord("G")):
                cycle_view()
            elif k in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key == 8:
                send_pose(0.0, 0.0)
                toast("云台回中")
            elif k == ord("a"):
                move_head(-control["step_deg"], 0)
            elif k == ord("d"):
                move_head(control["step_deg"], 0)
            elif k == ord("w"):
                move_head(0, control["step_deg"])
            elif k == ord("s"):
                move_head(0, -control["step_deg"])
            elif k in (ord("A"), ord("z"), ord("Z")):
                move_head(-control["step_deg_big"], 0)
            elif k in (ord("D"), ord("x"), ord("X")):
                move_head(control["step_deg_big"], 0)
            elif k in (ord("W"), ord("c"), ord("C")):
                move_head(0, control["step_deg_big"])
            elif k in (ord("S"), ord("v"), ord("V")):
                move_head(0, -control["step_deg_big"])
            elif k in (ord("1"), ord("2"), ord("3"), ord("4"), ord("0")):
                labels = {"1": "COVER_START", "2": "COVER_END", "3": "MOVE_START", "4": "MOVE_END", "0": "MARK"}
                apply_event(labels[chr(k)])
    finally:
        cap.release()
        head.close()
        writer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
