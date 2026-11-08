"""Night pilot: action-conditioned next-frame prediction on the wardrobe data.

This is a quick pilot, not the final T5 implementation. It uses consecutive
frames within each run, splits by run, and trains True / None models. Shuffle
is evaluated counterfactually with the True model.

Run:
  .venv\\Scripts\\python.exe -B experiments\\train_night_pilot.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "experiments"
OUT = ROOT / "data" / "results" / "night_pilot"
OUT.mkdir(parents=True, exist_ok=True)
IMG = 64
BATCH = 64
EPOCHS = 6
SEED = 0


def load_runs() -> list[dict]:
    runs = []
    for r in sorted(DATA.glob("train_random_20261108_*")):
        frames = sorted((r / "frames").glob("*.jpg"))
        idx = r / "index.csv"
        if len(frames) < 20 or not idx.exists():
            continue
        rows = list(csv.DictReader(idx.open(encoding="utf-8")))
        if len(rows) != len(frames):
            continue
        runs.append({"dir": r, "frames": frames, "rows": rows})
    return runs


def preload(runs: list[dict]) -> dict[str, np.ndarray]:
    cache = {}
    for run in runs:
        for p in run["frames"]:
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
            cache[str(p)] = im.astype(np.uint8)
    return cache


def build_pairs(runs: list[dict]) -> list[tuple[str, str, float, float]]:
    pairs = []
    for run in runs:
        rows = run["rows"]
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            # pair t -> t+1 must use the action that produced t+1 (row b)
            pairs.append((str(run["dir"] / a["file"]), str(run["dir"] / b["file"]),
                          float(b["dpan"]), float(b["dtilt"])))
    return pairs


def to_tensor(im: np.ndarray) -> torch.Tensor:
    x = im.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(x).permute(2, 0, 1)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
        )
        self.act = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.dec = nn.Sequential(
            nn.Linear(256 + 32, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        return self.dec(torch.cat([z, self.act(a)], dim=1))


def run_epoch(model, pairs, cache, device, opt=None, train=True, none_action=False, shuffle=False):
    if train:
        model.train()
    else:
        model.eval()
    order = list(range(len(pairs)))
    if train:
        random.shuffle(order)
    total = 0.0
    n = 0
    loss_fn = nn.MSELoss()
    for start in range(0, len(order), BATCH):
        ids = order[start:start + BATCH]
        xs, ys, acts = [], [], []
        for i in ids:
            pa, pb, dp, dt = pairs[i]
            if pa not in cache or pb not in cache:
                continue
            xs.append(to_tensor(cache[pa])); ys.append(to_tensor(cache[pb]))
            acts.append([dp / 12.0, dt / 12.0])
        if not xs:
            continue
        x = torch.stack(xs).to(device); y = torch.stack(ys).to(device)
        a = torch.tensor(acts, dtype=torch.float32, device=device)
        if none_action:
            a = torch.zeros_like(a)
        if shuffle:
            a = a[torch.randperm(a.shape[0], device=device)]
        if train:
            opt.zero_grad()
        with torch.set_grad_enabled(train):
            pred = model(x, a)
            loss = loss_fn(pred, y)
            if train:
                loss.backward(); opt.step()
        total += loss.item() * len(xs); n += len(xs)
    return total / max(1, n)


def evaluate(model, pairs, cache, device, none_action=False, shuffle=False):
    model.eval()
    errs = []
    loss_fn = nn.MSELoss(reduction="none")
    with torch.no_grad():
        for start in range(0, len(pairs), BATCH):
            ids = range(start, min(start + BATCH, len(pairs)))
            xs, ys, acts = [], [], []
            for i in ids:
                pa, pb, dp, dt = pairs[i]
                xs.append(to_tensor(cache[pa])); ys.append(to_tensor(cache[pb]))
                acts.append([dp / 12.0, dt / 12.0])
            x = torch.stack(xs).to(device); y = torch.stack(ys).to(device)
            a = torch.tensor(acts, dtype=torch.float32, device=device)
            if none_action:
                a = torch.zeros_like(a)
            if shuffle:
                a = a[torch.randperm(a.shape[0], device=device)]
            pred = model(x, a)
            errs.append(loss_fn(pred, y).mean(dim=(1, 2, 3)).cpu())
    e = torch.cat(errs)
    return float(e.mean()), float(e.median())


def probe_latent(model, pairs, cache, device):
    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for start in range(0, len(pairs), BATCH):
            ids = range(start, min(start + BATCH, len(pairs)))
            xs, acts = [], []
            for i in ids:
                pa, pb, dp, dt = pairs[i]
                xs.append(to_tensor(cache[pa])); acts.append([dp, dt])
            x = torch.stack(xs).to(device)
            zs.append(model.enc(x).cpu().numpy()); ys.append(np.array(acts))
    z = np.concatenate(zs); y = np.concatenate(ys)
    out = {}
    for j, name in enumerate(["dpan", "dtilt"]):
        reg = Ridge(alpha=1.0).fit(z, y[:, j])
        pred = reg.predict(z)
        out[name] = {"r2": float(r2_score(y[:, j], pred)),
                     "mae": float(mean_absolute_error(y[:, j], pred))}
    return out


def main() -> None:
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)
    runs = load_runs()
    print("runs", len(runs))
    random.shuffle(runs)
    n_val = max(5, len(runs) // 5)
    val_runs, train_runs = runs[:n_val], runs[n_val:]
    print("train runs", len(train_runs), "val runs", len(val_runs))
    cache = preload(runs)
    train_pairs = build_pairs(train_runs); val_pairs = build_pairs(val_runs)
    print("train pairs", len(train_pairs), "val pairs", len(val_pairs))

    results = {}
    for name, none_action in [("true", False), ("none", True)]:
        print("\n===", name, "===")
        model = Net().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for ep in range(EPOCHS):
            tr = run_epoch(model, train_pairs, cache, device, opt, True, none_action, False)
            va = evaluate(model, val_pairs, cache, device, none_action, False)[0]
            print(f"epoch {ep+1}: train {tr:.5f} val {va:.5f}")
        mse, med = evaluate(model, val_pairs, cache, device, none_action, False)
        results[name] = {"mse": mse, "median": med}
        if name == "true":
            results["shuffle"] = {"mse": evaluate(model, val_pairs, cache, device, False, True)[0]}
            results["probe"] = probe_latent(model, val_pairs, cache, device)
            torch.save(model.state_dict(), OUT / "true_model.pt")
        else:
            results["none_probe"] = probe_latent(model, val_pairs, cache, device)
            torch.save(model.state_dict(), OUT / "none_model.pt")

    (OUT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
