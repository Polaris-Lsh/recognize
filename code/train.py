r"""Train SACP on nighttime wardrobe data with multi-task learning.

Run:
  cd D:\Dev\maybe-useful\recognition
  $env:PYTHONPATH = "code"
  .venv\Scripts\python.exe -B code/train.py --mode smoke
  .venv\Scripts\python.exe -B code/train.py --mode train
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models.sacp import SACP
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"
RESULTS = ROOT / "data" / "results" / "T6"
RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 64
BATCH = 32
EPOCHS = 6
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class NightDataset(Dataset):
    """Load consecutive frame pairs from run CSVs."""

    def __init__(self, runs: list[Path], img_size: int = 64, max_pairs: int | None = None):
        self.img_size = img_size
        self.pairs = []  # List of (img_path_t, img_path_t1, dpan, dtilt)

        for run_dir in runs:
            idx_path = run_dir / "index.csv"
            if not idx_path.exists():
                continue
            rows = list(csv.DictReader(idx_path.open(encoding="utf-8")))
            if len(rows) < 2:
                continue

            for i in range(len(rows) - 1):
                row_t = rows[i]
                row_t1 = rows[i + 1]
                img_t = run_dir / row_t["file"]
                img_t1 = run_dir / row_t1["file"]
                if img_t.exists() and img_t1.exists():
                    # IMPORTANT: dpan/dtilt on row_t is the action that produced
                    # frame_t. The transition t -> t+1 must use row_t1's action.
                    dpan = float(row_t1["dpan"])
                    dtilt = float(row_t1["dtilt"])
                    self.pairs.append((str(img_t), str(img_t1), dpan, dtilt))

        if max_pairs:
            random.shuffle(self.pairs)
            self.pairs = self.pairs[:max_pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_t_path, img_t1_path, dpan, dtilt = self.pairs[idx]
        img_t = cv2.imread(img_t_path)
        img_t1 = cv2.imread(img_t1_path)

        if img_t is None or img_t1 is None:
            return None  # Skip broken pairs

        # Resize and normalize
        img_t = cv2.resize(img_t, (self.img_size, self.img_size))
        img_t1 = cv2.resize(img_t1, (self.img_size, self.img_size))
        img_t = cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        img_t1 = cv2.cvtColor(img_t1, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0

        img_t = torch.from_numpy(img_t).permute(2, 0, 1)
        img_t1 = torch.from_numpy(img_t1).permute(2, 0, 1)
        action = torch.tensor([dpan / 12.0, dtilt / 12.0], dtype=torch.float32)

        return img_t, img_t1, action


def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if not batch:
        return None
    return torch.stack([x[0] for x in batch]), torch.stack([x[1] for x in batch]), torch.stack([x[2] for x in batch])


def load_splits(seed: int = SEED) -> dict:
    """Run-level train/val/test split.

    - train/val/test_same: wardrobe night runs, split by run.
    - test_cross: desk runs, never trained on.
    """
    wardrobe = sorted([r for r in DATA.glob("train_random_*") if r.is_dir()])
    desk = sorted([r for r in DATA.glob("train_T6_desk_*") if r.is_dir()])
    extra_test = sorted([
        r for r in DATA.glob("test_*")
        if r.is_dir() and not r.name.startswith("test_same_")
    ])
    test_same_desk = sorted([r for r in DATA.glob("test_same_*") if r.is_dir()])
    extra_train = sorted([
        r for r in DATA.glob("train_*")
        if r.is_dir()
        and not r.name.startswith("train_random_")
        and not r.name.startswith("train_T6_desk_")
    ])
    random.Random(seed).shuffle(wardrobe)
    n_test_same = max(1, int(len(wardrobe) * 0.12))
    n_val = max(1, int(len(wardrobe) * 0.16))
    n_train = len(wardrobe) - n_test_same - n_val
    train_runs = wardrobe[:n_train] + extra_train
    val_runs = wardrobe[n_train:n_train + n_val]
    test_same = wardrobe[n_train + n_val:]
    test_cross = desk + extra_test
    split = {
        "seed": seed,
        "train": [r.name for r in train_runs],
        "val": [r.name for r in val_runs],
        "test_same": [r.name for r in test_same],
        "test_same_desk": [r.name for r in test_same_desk],
        "test_cross": [r.name for r in test_cross],
        "extra_train": [r.name for r in extra_train],
        "note": "run-level; test_* never used for training/tuning; action for pair uses row_t1",
    }
    (RESULTS / "splits.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return split


def load_train_val_split(split_ratio: float = 0.8):
    """Backward-compatible wrapper; use load_splits for test sets."""
    split = load_splits()
    return split["train"], split["val"]


def train_epoch(model, train_loader, opt, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in train_loader:
        if batch is None:
            continue
        img_t, img_t1, action = batch
        img_t, img_t1, action = img_t.to(device), img_t1.to(device), action.to(device)

        out = model(img_t, action)

        # Multi-task losses
        loss_pred = nn.MSELoss()(out.x_pred, img_t1)
        loss_recon = nn.MSELoss()(out.x_recon, img_t)
        loss_action = nn.MSELoss()(out.a_pred, action)

        # Mask regularization: encourage sparsity
        mask_sum = out.masks.sum(dim=1)  # (B, H, W)
        loss_mask_reg = (mask_sum - 1.0).abs().mean()

        alpha, beta, gamma, delta = 1.0, 0.5, 0.3, 0.1
        loss = alpha * loss_pred + beta * loss_recon + gamma * loss_action + delta * loss_mask_reg

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


def eval_epoch(model, val_loader, device):
    model.eval()
    metrics = {
        "loss_pred": 0.0,
        "loss_recon": 0.0,
        "loss_action": 0.0,
        "mse_pred": 0.0,
        "r2_action": 0.0,
    }
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            img_t, img_t1, action = batch
            img_t, img_t1, action = img_t.to(device), img_t1.to(device), action.to(device)

            out = model(img_t, action)

            loss_pred = nn.MSELoss()(out.x_pred, img_t1).item()
            loss_recon = nn.MSELoss()(out.x_recon, img_t).item()
            loss_action = nn.MSELoss()(out.a_pred, action).item()

            metrics["loss_pred"] += loss_pred
            metrics["loss_recon"] += loss_recon
            metrics["loss_action"] += loss_action
            metrics["mse_pred"] += loss_pred  # Use loss_pred as MSE
            n_batches += 1

    for key in metrics:
        metrics[key] /= max(1, n_batches)

    return metrics


def smoke_test():
    """Quick 10-step smoke test with one run."""
    print("[SMOKE] Loading data...")
    runs = sorted([r for r in DATA.glob("train_random_*") if r.is_dir()])[:1]
    if not runs:
        print("  No smoke runs found; skipping")
        return

    dataset = NightDataset(runs, img_size=IMG_SIZE)
    if len(dataset) < 2:
        print(f"  Too few pairs ({len(dataset)}); skipping")
        return

    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, collate_fn=collate_fn)

    print(f"[SMOKE] Building model...")
    model = SACP(img_size=IMG_SIZE, num_slots=4, z_dim=256).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"[SMOKE] Running 1 epoch...")
    loss = train_epoch(model, loader, opt, DEVICE)
    print(f"  epoch 1: train loss {loss:.5f}")

    metrics = eval_epoch(model, loader, DEVICE)
    print(f"  eval metrics: {metrics}")

    results = {"mode": "smoke", "loss": loss, "metrics": metrics}
    (RESULTS / "smoke.json").write_text(json.dumps(results, indent=2))
    print(f"[SMOKE] Results saved to {RESULTS / 'smoke.json'}")


def train_full():
    """Full training on night data."""
    print("[TRAIN] Splitting runs...")
    split = load_splits()
    train_runs = [DATA / n for n in split["train"]]
    val_runs = [DATA / n for n in split["val"]]
    print(f"  train: {len(train_runs)} runs")
    print(f"  val: {len(val_runs)} runs")
    print(f"  test_same: {len(split['test_same'])} runs")
    print(f"  test_cross: {len(split['test_cross'])} runs (never trained)")

    print("[TRAIN] Loading datasets...")
    train_dataset = NightDataset(train_runs, img_size=IMG_SIZE)
    val_dataset = NightDataset(val_runs, img_size=IMG_SIZE)
    print(f"  train: {len(train_dataset)} pairs")
    print(f"  val: {len(val_dataset)} pairs")

    train_loader = DataLoader(train_dataset, batch_size=BATCH, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH, shuffle=False, collate_fn=collate_fn, num_workers=0)

    print("[TRAIN] Building model...")
    model = SACP(img_size=IMG_SIZE, num_slots=4, z_dim=256).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_loss = float('inf')
    history = []

    for ep in range(EPOCHS):
        print(f"\n[EPOCH {ep+1}/{EPOCHS}]")
        tr_loss = train_epoch(model, train_loader, opt, DEVICE)
        val_metrics = eval_epoch(model, val_loader, DEVICE)
        val_loss = val_metrics["loss_pred"]

        print(f"  train loss: {tr_loss:.5f}")
        print(f"  val loss_pred: {val_loss:.5f}")
        print(f"  val metrics: {val_metrics}")

        history.append({
            "epoch": ep + 1,
            "train_loss": tr_loss,
            "val_metrics": val_metrics
        })

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), RESULTS / "model_best.pt")
            print(f"  → saved best model")

    torch.save(model.state_dict(), RESULTS / "model_final.pt")
    (RESULTS / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"\n[TRAIN] Done. Results: {RESULTS}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Device: {DEVICE}")

    if args.mode == "smoke":
        smoke_test()
    else:
        train_full()


if __name__ == "__main__":
    main()
