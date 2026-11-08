r"""Live AR-style viewer: Tony Stark HUD for vision model.

Run:
  cd D:\Dev\maybe-useful\recognition
  $env:PYTHONPATH="code"
  .venv\Scripts\python.exe code/live_viewer.py --model data/results/T6/model_best.pt --fullscreen
"""
from __future__ import annotations

import argparse
import time
import cv2
import numpy as np
import torch
from pathlib import Path

from models.sacp import SACP
from devices.head_client import HeadClient

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Arc Reactor cyan
COLOR_CYAN = (255, 200, 0)
COLOR_BLUE = (255, 100, 0)
COLOR_GREEN = (0, 255, 100)
COLOR_ORANGE = (0, 165, 255)
COLOR_RED = (0, 50, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY = (150, 150, 150)


def draw_line(img, x1, y1, x2, y2, color, thickness=2):
    """Anti-aliased line."""
    cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)


def draw_arc(img, cx, cy, r, start_deg, end_deg, color, thickness=3):
    """Draw circular arc."""
    cv2.ellipse(img, (int(cx), int(cy)), (int(r), int(r)), 0, start_deg, end_deg, color, thickness, cv2.LINE_AA)


def draw_crosshair(img, cx, cy, size=40, color=COLOR_CYAN):
    """Draw center crosshair."""
    draw_line(img, cx - size, cy, cx - size // 3, cy, color, 2)
    draw_line(img, cx + size // 3, cy, cx + size, cy, color, 2)
    draw_line(img, cx, cy - size, cx, cy - size // 3, color, 2)
    draw_line(img, cx, cy + size // 3, cx, cy + size, color, 2)
    cv2.circle(img, (int(cx), int(cy)), 3, color, -1, cv2.LINE_AA)


def draw_corner_brackets(img, x, y, w, h, size=30, color=COLOR_CYAN, thickness=3):
    """Draw corner L-brackets."""
    # Top-left
    draw_line(img, x, y, x + size, y, color, thickness)
    draw_line(img, x, y, x, y + size, color, thickness)
    # Top-right
    draw_line(img, x + w - size, y, x + w, y, color, thickness)
    draw_line(img, x + w, y, x + w, y + size, color, thickness)
    # Bottom-left
    draw_line(img, x, y + h - size, x, y + h, color, thickness)
    draw_line(img, x, y + h, x + size, y + h, color, thickness)
    # Bottom-right
    draw_line(img, x + w - size, y + h, x + w, y + h, color, thickness)
    draw_line(img, x + w, y + h - size, x + w, y + h, color, thickness)


def draw_text_with_bg(img, text, x, y, font_scale=0.6, color=COLOR_CYAN, thickness=2, bg_alpha=0.7):
    """Draw text with dark background."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Background
    bg = img[y - th - 8:y + baseline + 2, x - 5:x + tw + 5].copy()
    overlay = np.zeros_like(bg)
    img[y - th - 8:y + baseline + 2, x - 5:x + tw + 5] = cv2.addWeighted(bg, 1 - bg_alpha, overlay, bg_alpha, 0)

    # Text
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_data_panel(img, x, y, w, h, title, lines, color=COLOR_CYAN, editable=False):
    """Draw framed data panel with optional editable indicator."""
    # Frame
    draw_corner_brackets(img, x, y, w, h, 20, color, 2)

    # Title bar
    draw_line(img, x, y + 30, x + w, y + 30, color, 1)
    title_text = f"{title}" + (" [CUSTOM]" if editable else "")
    draw_text_with_bg(img, title_text, x + 10, y + 22, 0.5, color, 2, 0.8)

    # Content
    cy = y + 55
    for line_text, line_color in lines:
        if cy > y + h - 20:
            break
        draw_text_with_bg(img, line_text, x + 15, cy, 0.5, line_color, 1, 0.6)
        cy += 25


def mask_overlay(base: np.ndarray, masks: torch.Tensor, alpha: float = 0.3) -> np.ndarray:
    """Overlay slot attention masks as glowing edges."""
    K = masks.shape[0]
    h, w = base.shape[:2]
    colors = [COLOR_CYAN, COLOR_GREEN, COLOR_ORANGE, COLOR_BLUE]

    result = base.copy()
    overlay = np.zeros_like(base)

    for k in range(K):
        mask = masks[k].cpu().numpy()
        mask_resized = cv2.resize(mask, (w, h))
        mask_norm = (mask_resized * 255).astype(np.uint8)

        # Edge detection for glowing outlines
        edges = cv2.Canny(mask_norm, 50, 150)
        edges_colored = np.zeros_like(base)
        edges_colored[edges > 0] = colors[k % len(colors)]

        # Glow effect
        edges_blur = cv2.GaussianBlur(edges_colored, (7, 7), 0)
        overlay = cv2.addWeighted(overlay, 1.0, edges_blur, 0.7, 0)

    return cv2.addWeighted(result, 1.0, overlay, alpha, 0)


class LiveViewer:
    def __init__(self, model_path: str, camera_id: int = 1, port: str = "COM4", backend: str = "msmf", fullscreen: bool = False):
        print(f"[JARVIS] Loading model from {model_path}...")
        self.model = SACP(img_size=64, num_slots=4, z_dim=256).to(DEVICE)
        state = torch.load(model_path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()

        print(f"[JARVIS] Opening camera {camera_id} ({backend})...")
        backend_flag = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[backend]
        self.cap = cv2.VideoCapture(camera_id, backend_flag)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {camera_id} failed to open")

        for _ in range(10):
            self.cap.read()

        print(f"[JARVIS] Connecting to head at {port}...")
        self.head = HeadClient(port)
        self.head.connect()

        self.prev_status = None
        self.prev_frame_small = None
        self.prev_a_pred = None
        self.fullscreen = fullscreen
        self.fps_buffer = []

        # Custom panel data (can be modified at runtime)
        self.custom_panels = {
            "system": {
                "enabled": True,
                "lines": [
                    ("VISUAL CORTEX", COLOR_GREEN),
                    ("MODEL: SACP v1.0", COLOR_GRAY),
                    ("SLOTS: 4", COLOR_GRAY),
                    ("LATENT: 256D", COLOR_GRAY),
                ]
            },
            "pose": {
                "enabled": True,
                "color": COLOR_ORANGE
            },
            "metrics": {
                "enabled": True,
            },
            "action": {
                "enabled": True,
            },
            "confidence": {
                "enabled": True,
            },
            "preview": {
                "enabled": True,
            }
        }

        print("[JARVIS] Systems online. HUD active.")
        print("[JARVIS] Panel customization: Modify self.custom_panels dict to change display")

    def run(self):
        window_name = "CLAIRE HUD"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        show_pred = True
        show_masks = True
        frame_count = 0

        while True:
            t0 = time.time()

            ret, frame = self.cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            display = frame.copy()

            # Get head status
            status = self.head.read_latest()
            last_action = None
            if status is not None and self.prev_status is not None:
                last_action = np.array([status.pan - self.prev_status.pan,
                                        status.tilt - self.prev_status.tilt])

            # Prepare model input
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_small = cv2.resize(frame_rgb, (64, 64))
            frame_norm = (frame_small.astype(np.float32) / 127.5 - 1.0)
            frame_tensor = torch.from_numpy(frame_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

            # Current frame: recon/masks/action-head. For x_pred we need an action;
            # use zero here and show a separate LAGGED prediction below.
            with torch.no_grad():
                out = self.model(frame_tensor, torch.zeros(1, 2, device=DEVICE))

            # LAGGED CHECK: previous frame + action that produced current frame
            # predicts the CURRENT frame. This matches the training pair
            # (x_{t-1}, a_t) -> x_t and gives an honest one-step error.
            if self.prev_frame_small is not None and last_action is not None:
                a_check = torch.tensor([[last_action[0] / 12.0, last_action[1] / 12.0]],
                                       dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    check = self.model(self.prev_frame_small, a_check)
                x_pred = ((check.x_pred[0].clamp(-1, 1) + 1) / 2 * 255).cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
                lagged_mse = ((x_pred.astype(np.float32) - frame_small.astype(np.float32)) ** 2).mean()
            else:
                x_pred = ((out.x_pred[0].clamp(-1, 1) + 1) / 2 * 255).cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
                lagged_mse = None

            x_recon = ((out.x_recon[0].clamp(-1, 1) + 1) / 2 * 255).cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
            a_pred = out.a_pred[0].cpu().numpy() * 12.0
            masks = out.masks[0]

            # Prediction overlay (subtle, ghost-like)
            if show_pred:
                pred_resized = cv2.resize(x_pred, (w, h))
                pred_bgr = cv2.cvtColor(pred_resized, cv2.COLOR_RGB2BGR)
                display = cv2.addWeighted(display, 0.85, pred_bgr, 0.15, 0)

            # Mask overlay (glowing edges)
            if show_masks:
                display = mask_overlay(display, masks, alpha=0.5)

            # === HUD OVERLAY ===
            # Top-left: System Status
            if self.custom_panels["system"]["enabled"]:
                draw_data_panel(display, 30, 30, 280, 160, "SYSTEM",
                              self.custom_panels["system"]["lines"], COLOR_CYAN, editable=True)

            # Top-center: Head Pose
            if self.custom_panels["pose"]["enabled"] and status:
                lines_head = [
                    ("HEAD ORIENTATION", COLOR_ORANGE),
                    (f"PAN:  {status.pan:+7.2f}deg", COLOR_WHITE),
                    (f"TILT: {status.tilt:+7.2f}deg", COLOR_WHITE),
                ]
                draw_data_panel(display, w // 2 - 140, 30, 280, 140, "POSE", lines_head,
                              self.custom_panels["pose"].get("color", COLOR_ORANGE))

            # Top-right: FPS & Performance
            if self.custom_panels["metrics"]["enabled"]:
                fps = len(self.fps_buffer) / max(1, sum(self.fps_buffer))
                lines_perf = [
                    ("PERFORMANCE", COLOR_GREEN),
                    (f"FPS: {fps:.1f}", COLOR_WHITE),
                    (f"DEVICE: {DEVICE.upper()}", COLOR_GRAY),
                ]
                draw_data_panel(display, w - 310, 30, 280, 130, "METRICS", lines_perf, COLOR_GREEN)

            # Bottom-left: Action Analysis
            if self.custom_panels["action"]["enabled"]:
                action_err = None
                if last_action is not None and self.prev_a_pred is not None:
                    action_err = float(np.sqrt((last_action[0] - self.prev_a_pred[0]) ** 2 +
                                               (last_action[1] - self.prev_a_pred[1]) ** 2))
                action_color = COLOR_GREEN if action_err is not None and action_err < 3 else COLOR_ORANGE if action_err is not None and action_err < 6 else COLOR_GRAY

                lines_action = [
                    ("MOTOR / LAGGED", action_color),
                    (f"LAST:  pan={0 if last_action is None else last_action[0]:+5.1f}  tilt={0 if last_action is None else last_action[1]:+5.1f}", COLOR_WHITE),
                    (f"NEXT GUESS: pan={a_pred[0]:+5.1f}  tilt={a_pred[1]:+5.1f}", COLOR_CYAN),
                    (f"LAST ERR: {'n/a' if action_err is None else f'{action_err:.2f} deg'}", action_color),
                ]
                draw_data_panel(display, 30, h - 190, 350, 160, "MOTOR", lines_action, action_color)

            # Bottom-center: Model confidence indicator
            if self.custom_panels["confidence"]["enabled"]:
                pred_mse = lagged_mse
                confidence = 0.0 if pred_mse is None else max(0.0, 100.0 - pred_mse / 50.0)

                conf_x = w // 2 - 150
                conf_y = h - 80
                conf_w = 300
                conf_h = 20

                # Bar background
                cv2.rectangle(display, (conf_x, conf_y), (conf_x + conf_w, conf_y + conf_h), COLOR_GRAY, 1, cv2.LINE_AA)
                # Bar fill
                fill_w = int(conf_w * confidence / 100)
                bar_color = COLOR_GREEN if confidence > 70 else COLOR_ORANGE if confidence > 40 else COLOR_RED
                cv2.rectangle(display, (conf_x, conf_y), (conf_x + fill_w, conf_y + conf_h), bar_color, -1, cv2.LINE_AA)

                draw_text_with_bg(display, f"LAGGED MSE: {'n/a' if pred_mse is None else f'{pred_mse:.1f}'}", conf_x + 60, conf_y - 10, 0.5, bar_color, 2, 0.8)

            # Bottom-right: Mini prediction preview
            if self.custom_panels["preview"]["enabled"]:
                preview_size = 200
                preview = cv2.resize(cv2.cvtColor(x_pred, cv2.COLOR_RGB2BGR), (preview_size, preview_size))
                px, py = w - preview_size - 30, h - preview_size - 30
                display[py:py + preview_size, px:px + preview_size] = preview
                draw_corner_brackets(display, px, py, preview_size, preview_size, 20, COLOR_BLUE, 2)
                draw_text_with_bg(display, "LAGGED PRED", px + 10, py - 10, 0.4, COLOR_BLUE, 1, 0.8)

            # Status bar at bottom
            status_text = f"[P] PRED: {'ON' if show_pred else 'OFF'}  [M] MASK: {'ON' if show_masks else 'OFF'}  [F] FULLSCREEN  [Q] QUIT"
            draw_text_with_bg(display, status_text, w // 2 - 300, h - 20, 0.45, COLOR_CYAN, 1, 0.7)

            cv2.imshow(window_name, display)

            # FPS tracking
            dt = time.time() - t0
            self.fps_buffer.append(dt)
            if len(self.fps_buffer) > 30:
                self.fps_buffer.pop(0)

            frame_count += 1
            self.prev_frame_small = frame_small
            self.prev_status = status
            self.prev_a_pred = a_pred

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord('p'):
                show_pred = not show_pred
                print(f"[HUD] Prediction overlay: {'ON' if show_pred else 'OFF'}")
            elif key == ord('m'):
                show_masks = not show_masks
                print(f"[HUD] Masks overlay: {'ON' if show_masks else 'OFF'}")
            elif key == ord('f'):
                self.fullscreen = not self.fullscreen
                if self.fullscreen:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    print("[HUD] Fullscreen: ON")
                else:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    print("[HUD] Fullscreen: OFF")

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        self.head.close()
        cv2.destroyAllWindows()
        print("[JARVIS] Systems offline.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    parser.add_argument("--fullscreen", action="store_true", help="Start in fullscreen")
    args = parser.parse_args()

    viewer = LiveViewer(args.model, args.camera, args.port, args.backend, args.fullscreen)
    viewer.run()


if __name__ == "__main__":
    main()
