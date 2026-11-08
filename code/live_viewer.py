r"""Live AR-style viewer: overlay predictions on real-time camera feed.

Run:
  cd D:\Dev\maybe-useful\recognition
  $env:PYTHONPATH="code"
  .venv\Scripts\python.exe code/live_viewer.py --model data/results/T6/model_best.pt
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


def overlay_alpha(base: np.ndarray, overlay: np.ndarray, alpha: float) -> np.ndarray:
    """Blend overlay onto base with alpha."""
    return (base * (1 - alpha) + overlay * alpha).astype(np.uint8)


def heatmap_overlay(base: np.ndarray, values: np.ndarray, alpha: float = 0.5, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """Overlay heatmap on base image."""
    h, w = base.shape[:2]
    hm = cv2.resize(values, (w, h))
    hm_norm = ((hm - hm.min()) / (hm.max() - hm.min() + 1e-8) * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_norm, colormap)
    return overlay_alpha(base, hm_color, alpha)


def mask_overlay(base: np.ndarray, masks: torch.Tensor, alpha: float = 0.3) -> np.ndarray:
    """Overlay slot attention masks as colored regions."""
    K = masks.shape[0]
    h, w = base.shape[:2]
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]

    result = base.copy()
    for k in range(K):
        mask = masks[k].cpu().numpy()
        mask_resized = cv2.resize(mask, (w, h))
        mask_norm = (mask_resized / (mask_resized.max() + 1e-8) * 255).astype(np.uint8)

        colored = np.zeros_like(base)
        colored[:, :] = colors[k % len(colors)]
        colored = cv2.applyColorMap(mask_norm, cv2.COLORMAP_HOT)

        result = overlay_alpha(result, colored, alpha * 0.5)

    return result


class LiveViewer:
    def __init__(self, model_path: str, camera_id: int = 1, port: str = "COM4", backend: str = "msmf"):
        print(f"Loading model from {model_path}...")
        self.model = SACP(img_size=64, num_slots=4, z_dim=256).to(DEVICE)
        state = torch.load(model_path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()

        print(f"Opening camera {camera_id} ({backend})...")
        backend_flag = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[backend]
        self.cap = cv2.VideoCapture(camera_id, backend_flag)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {camera_id} failed to open")

        # Warm up
        for _ in range(10):
            self.cap.read()

        print(f"Connecting to head at {port}...")
        self.head = HeadClient(port)
        self.head.connect()

        self.prev_action = np.array([0.0, 0.0])
        self.prev_frame = None

        print("Ready. Press 'q' to quit, 'r' to toggle reconstruction, 'p' to toggle prediction, 'm' to toggle masks")

    def run(self):
        show_recon = False
        show_pred = True
        show_masks = True

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Camera read failed")
                break

            # Get current head position
            status = self.head.read_latest()
            if status and self.prev_frame is not None:
                dpan = status.pan - self.prev_action[0]
                dtilt = status.tilt - self.prev_action[1]
            else:
                dpan, dtilt = 0.0, 0.0

            if status:
                self.prev_action = np.array([status.pan, status.tilt])

            # Prepare input
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_small = cv2.resize(frame_rgb, (64, 64))
            frame_norm = (frame_small.astype(np.float32) / 127.5 - 1.0)
            frame_tensor = torch.from_numpy(frame_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

            action = torch.tensor([[dpan / 12.0, dtilt / 12.0]], dtype=torch.float32).to(DEVICE)

            # Predict
            with torch.no_grad():
                out = self.model(frame_tensor, action)

            x_pred = ((out.x_pred[0].clamp(-1, 1) + 1) / 2 * 255).cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
            x_recon = ((out.x_recon[0].clamp(-1, 1) + 1) / 2 * 255).cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
            a_pred = out.a_pred[0].cpu().numpy() * 12.0
            masks = out.masks[0]

            # Build AR overlay on original resolution
            h, w = frame.shape[:2]
            display = frame.copy()

            # Overlay prediction as semi-transparent
            if show_pred:
                pred_resized = cv2.resize(x_pred, (w, h))
                pred_bgr = cv2.cvtColor(pred_resized, cv2.COLOR_RGB2BGR)
                display = overlay_alpha(display, pred_bgr, 0.3)

            # Overlay reconstruction in corner
            if show_recon:
                recon_resized = cv2.resize(x_recon, (w // 3, h // 3))
                recon_bgr = cv2.cvtColor(recon_resized, cv2.COLOR_RGB2BGR)
                display[10:10 + h // 3, 10:10 + w // 3] = recon_bgr

            # Overlay masks
            if show_masks:
                display = mask_overlay(display, masks, alpha=0.25)

            # Text overlay
            font = cv2.FONT_HERSHEY_SIMPLEX
            y = 30
            cv2.putText(display, f"Action (true):  pan={dpan:+.1f} tilt={dtilt:+.1f}", (10, y), font, 0.5, (0, 255, 0), 2)
            y += 25
            cv2.putText(display, f"Action (pred):  pan={a_pred[0]:+.1f} tilt={a_pred[1]:+.1f}", (10, y), font, 0.5, (255, 255, 0), 2)
            y += 25

            if status:
                cv2.putText(display, f"Head: pan={status.pan:+.1f} tilt={status.tilt:+.1f}", (10, y), font, 0.5, (100, 200, 255), 1)

            # Status indicators
            y = h - 60
            if show_pred:
                cv2.putText(display, "[P] Prediction ON", (10, y), font, 0.4, (0, 255, 0), 1)
                y += 20
            if show_recon:
                cv2.putText(display, "[R] Reconstruction ON", (10, y), font, 0.4, (0, 255, 0), 1)
                y += 20
            if show_masks:
                cv2.putText(display, "[M] Masks ON", (10, y), font, 0.4, (0, 255, 0), 1)

            cv2.imshow("Live AR Viewer", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                show_recon = not show_recon
            elif key == ord('p'):
                show_pred = not show_pred
            elif key == ord('m'):
                show_masks = not show_masks

            self.prev_frame = frame_small

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        self.head.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    args = parser.parse_args()

    viewer = LiveViewer(args.model, args.camera, args.port, args.backend)
    viewer.run()


if __name__ == "__main__":
    main()
