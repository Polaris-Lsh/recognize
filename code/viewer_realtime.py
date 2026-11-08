r"""Real-time viewer for SACP predictions.

Run:
  cd D:\Dev\maybe-useful\recognition
  $env:PYTHONPATH = "code"
  .venv\Scripts\python.exe code/viewer_realtime.py --model data/results/T6/model_best.pt --data-dir data/experiments/smoke_01
"""
from __future__ import annotations

import argparse
import csv
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from models.sacp import SACP

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path: str) -> SACP:
    model = SACP(img_size=64, num_slots=4, z_dim=256).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def load_run_pairs(data_dir: Path) -> list[tuple[Path, Path, float, float]]:
    """Load frame pairs from run CSV."""
    pairs = []
    idx_path = data_dir / "index.csv"
    if not idx_path.exists():
        print(f"  No index.csv in {data_dir}")
        return pairs

    rows = list(csv.DictReader(idx_path.open(encoding="utf-8")))
    for i in range(len(rows) - 1):
        row_t = rows[i]
        row_t1 = rows[i + 1]
        img_t = data_dir / row_t["file"]
        img_t1 = data_dir / row_t1["file"]
        if img_t.exists() and img_t1.exists():
            dpan = float(row_t["dpan"])
            dtilt = float(row_t["dtilt"])
            pairs.append((img_t, img_t1, dpan, dtilt))
    return pairs


def normalize_image(img: np.ndarray, to_range: tuple = (0, 1)) -> np.ndarray:
    """Normalize image to [-1, 1] for model, or [0, 1] for display."""
    img = img.astype(np.float32)
    if img.max() > 1:
        img = img / 255.0
    if to_range == (-1, 1):
        img = img * 2 - 1
    return img


def denormalize_image(img: torch.Tensor) -> np.ndarray:
    """Convert [-1, 1] tensor to [0, 255] uint8."""
    img = (img.clamp(-1, 1) + 1) / 2  # [-1, 1] → [0, 1]
    img = (img * 255).clamp(0, 255).cpu().numpy().astype(np.uint8)
    return img.transpose(1, 2, 0)  # CHW → HWC


def overlay_masks(img: np.ndarray, masks: torch.Tensor, alpha: float = 0.3) -> np.ndarray:
    """Overlay attention masks on image."""
    # masks: (K, H, W)
    K, H, W = masks.shape
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Create color map for each slot
    colors = [
        (255, 0, 0),     # Red
        (0, 255, 0),     # Green
        (0, 0, 255),     # Blue
        (255, 255, 0),   # Cyan
    ]

    for k in range(K):
        mask = masks[k].cpu().numpy()
        mask = (mask / mask.max() if mask.max() > 0 else mask) * 255
        mask = mask.astype(np.uint8)

        # Create colored overlay
        overlay = np.zeros_like(img_bgr)
        overlay[:, :] = colors[k % len(colors)]
        overlay = cv2.applyColorMap(mask, cv2.COLORMAP_JET)

        # Blend
        img_bgr = cv2.addWeighted(img_bgr, 1 - alpha, overlay, alpha, 0)

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def viewer(model_path: str, data_dir: str):
    """Interactive viewer."""
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)

    print(f"Loading data from {data_dir}...")
    data_dir = Path(data_dir)
    pairs = load_run_pairs(data_dir)
    if not pairs:
        print("No pairs found!")
        return

    print(f"Loaded {len(pairs)} pairs")
    print("Controls: SPACE=next, B=previous, S=save, Q=quit")

    idx = 0
    while True:
        if idx < 0:
            idx = 0
        if idx >= len(pairs):
            idx = len(pairs) - 1

        img_t_path, img_t1_path, dpan, dtilt = pairs[idx]

        # Load and preprocess
        img_t = cv2.imread(str(img_t_path))
        img_t = cv2.resize(img_t, (64, 64))
        img_t_rgb = cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB)
        img_t_norm = normalize_image(img_t_rgb.copy(), to_range=(-1, 1))
        img_t_tensor = torch.from_numpy(img_t_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        img_t1 = cv2.imread(str(img_t1_path))
        img_t1 = cv2.resize(img_t1, (64, 64))
        img_t1_rgb = cv2.cvtColor(img_t1, cv2.COLOR_BGR2RGB)

        action = torch.tensor([[dpan / 12.0, dtilt / 12.0]], dtype=torch.float32).to(DEVICE)

        # Forward
        with torch.no_grad():
            out = model(img_t_tensor, action)

        x_pred = denormalize_image(out.x_pred[0])
        x_recon = denormalize_image(out.x_recon[0])
        a_pred = out.a_pred[0].cpu().numpy() * 12.0
        masks = out.masks[0]  # (K, H, W)

        # Compute error map
        error = np.abs(x_pred.astype(np.float32) - img_t1_rgb.astype(np.float32)).mean(axis=2)
        error = (error / error.max() * 255).astype(np.uint8) if error.max() > 0 else error

        # Build canvas
        h, w = 64, 64
        canvas = np.ones((h * 2, w * 2, 3), dtype=np.uint8) * 128

        # Top-left: input
        canvas[:h, :w] = img_t_rgb

        # Top-right: prediction
        canvas[:h, w:] = x_pred

        # Bottom-left: reconstruction
        canvas[h:, :w] = x_recon

        # Bottom-right: error map (grayscale)
        error_rgb = cv2.applyColorMap(error, cv2.COLORMAP_JET)
        canvas[h:, w:] = error_rgb[:, :, ::-1]  # BGR → RGB

        # Add masks overlay on input
        img_with_masks = overlay_masks(img_t_rgb.copy(), masks, alpha=0.2)
        canvas[:h, :w] = img_with_masks

        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_y = 15
        texts = [
            f"Frame {idx} / {len(pairs) - 1}",
            f"Action (true):  Δpan={dpan:+.2f} Δtilt={dtilt:+.2f}",
            f"Action (pred):  Δpan={a_pred[0]:+.2f} Δtilt={a_pred[1]:+.2f}",
            f"Pred MSE: {((x_pred.astype(np.float32) - img_t1_rgb.astype(np.float32)) ** 2).mean():.4f}",
        ]
        for i, text in enumerate(texts):
            cv2.putText(canvas, text, (10, text_y + i * 20), font, 0.4, (255, 255, 255), 1)

        # Display
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        cv2.imshow("SACP Viewer", canvas_bgr)

        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            idx += 1
        elif key == ord('b'):
            idx -= 1
        elif key == ord('s'):
            out_path = f"frame_{idx:03d}.png"
            cv2.imwrite(out_path, canvas_bgr)
            print(f"Saved {out_path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--data-dir", required=True, help="Path to run data directory")
    args = parser.parse_args()

    viewer(args.model, args.data_dir)
