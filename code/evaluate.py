"""Evaluate T6 checkpoint with trivial and action baselines.

Run:
  cd D:/Dev/maybe-useful/recognition
  $env:PYTHONPATH="code"
  .venv\\Scripts\\python.exe -B code/evaluate.py --model data/results/T6/model_best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import train
from models.sacp import SACP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/results/T6/model_best.pt")
    ap.add_argument("--split", choices=["train", "val", "test_same", "test_same_desk", "test_cross"], default="val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/results/T6/eval.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    splits = train.load_splits(seed=args.seed)
    train_runs = [train.DATA / n for n in splits["train"]]
    runs = [train.DATA / n for n in splits[args.split]]
    ds = train.NightDataset(runs)
    dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=train.collate_fn)
    # Real mean-target baseline from the training split (not zero image).
    mean_ds = train.NightDataset(train_runs)
    mean_frame = torch.zeros(3, 64, 64)
    mean_n = 0
    for i in range(len(mean_ds)):
        item = mean_ds[i]
        if item is None:
            continue
        mean_frame += item[1]
        mean_n += 1
    mean_frame /= max(1, mean_n)
    model = SACP().to(train.DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=train.DEVICE))
    model.eval()

    n = 0
    mse = {"true": 0.0, "zero": 0.0, "shuffle": 0.0, "copy": 0.0, "mean": 0.0}
    aerr = []
    masks = []
    loss = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for batch in dl:
            if batch is None:
                continue
            x, y, a = batch
            x, y, a = x.to(train.DEVICE), y.to(train.DEVICE), a.to(train.DEVICE)
            out = model(x, a)
            mse["true"] += loss(out.x_pred, y).item()
            mse["zero"] += loss(model(x, torch.zeros_like(a)).x_pred, y).item()
            perm = torch.randperm(a.shape[0], device=a.device)
            mse["shuffle"] += loss(model(x, a[perm]).x_pred, y).item()
            mse["copy"] += loss(x, y).item()
            mse["mean"] += loss(mean_frame.to(y.device).expand_as(y), y).item()
            aerr.append(((out.a_pred - a) * 12.0).cpu())
            masks.append(out.masks.cpu())
            n += y.numel()
    for k in mse:
        mse[k] /= max(1, n)
    err = torch.cat(aerr)
    m = torch.cat(masks)
    result = {
        "model": args.model,
        "split": args.split,
        "runs": len(runs),
        "pairs": len(ds),
        "mse_normalized": mse,
        "action_rmse_deg": {"dpan": float(err.pow(2).mean(0).sqrt()[0]),
                            "dtilt": float(err.pow(2).mean(0).sqrt()[1])},
        "mask_spatial_std": {"h": float(m.std(dim=2).mean()), "w": float(m.std(dim=3).mean())},
        "mask_reg": float((m.sum(1) - 1).abs().mean()),
        "mean_frame": "computed from training split",
        "note": "MSE normalized [-1,1]; copy=current frame; mean=training mean target",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
