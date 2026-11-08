"""Visualize the night pilot: MSE bars + prediction examples."""
from __future__ import annotations

import csv
import glob
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.train_night_pilot import (
    Net, build_pairs, load_runs, preload, to_tensor, IMG,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "results" / "night_pilot"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    names = ["true", "none", "shuffle"]
    vals = [metrics[n]["mse"] for n in names]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(names, vals, color=["#2a9d8f", "#8d99ae", "#e76f51"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("val MSE (normalized)")
    ax.set_title("Night pilot: next-frame prediction")
    fig.tight_layout()
    fig.savefig(OUT / "metrics.png", dpi=160)
    plt.close(fig)

    runs = load_runs()
    random.seed(0); random.shuffle(runs)
    n_val = max(5, len(runs) // 5)
    val_runs = runs[:n_val]
    cache = preload(val_runs)
    pairs = build_pairs(val_runs)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    true_model = Net().to(device); true_model.load_state_dict(torch.load(OUT / "true_model.pt", map_location=device)); true_model.eval()
    none_model = Net().to(device); none_model.load_state_dict(torch.load(OUT / "none_model.pt", map_location=device)); none_model.eval()

    picks = [0, len(pairs) // 3, 2 * len(pairs) // 3, len(pairs) - 1]
    rows = []
    with torch.no_grad():
        for idx in picks:
            pa, pb, dp, dt = pairs[idx]
            x = to_tensor(cache[pa]).unsqueeze(0).to(device)
            y = to_tensor(cache[pb]).unsqueeze(0).to(device)
            a = torch.tensor([[dp / 12.0, dt / 12.0]], dtype=torch.float32, device=device)
            pt = true_model(x, a)
            pn = none_model(x, torch.zeros_like(a))
            # shuffle action from another sample
            other = pairs[(idx + 7) % len(pairs)]
            a_s = torch.tensor([[other[2] / 12.0, other[3] / 12.0]], dtype=torch.float32, device=device)
            ps = true_model(x, a_s)
            def img(t):
                arr = ((t[0].cpu().numpy().transpose(1, 2, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
                return arr
            rows.append([img(x), img(y), img(pt), img(pn), img(ps)])

    fig, axes = plt.subplots(len(rows), 5, figsize=(12, 2.6 * len(rows)))
    titles = ["input t", "target t+1", "true action", "no action", "shuffled action"]
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            axes[r, c].imshow(im); axes[r, c].axis("off")
            if r == 0: axes[r, c].set_title(titles[c], fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "predictions.png", dpi=170)
    plt.close(fig)
    print("wrote", OUT / "metrics.png", OUT / "predictions.png")


if __name__ == "__main__":
    main()
