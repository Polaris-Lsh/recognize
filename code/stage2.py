r"""Stage 2 / E2.1: temporal latent state and occlusion persistence.

This is a small recurrent latent model, not a semantic vision system.
Train on self/external/handheld sequences; test on the held-out occlusion run.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiments"
OUT = ROOT / "data" / "results" / "E2.1"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG = 64
SEQ = 8


def norm(im: np.ndarray) -> torch.Tensor:
    im = cv2.cvtColor(cv2.resize(im, (IMG, IMG)), cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(im).permute(2, 0, 1)


class SeqDataset(Dataset):
    def __init__(self, run_names: list[str], seq: int = SEQ, stride: int = 2):
        self.sequences = []
        for name in run_names:
            d = DATA / name
            rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
            for i in range(0, len(rows) - seq + 1, stride):
                chunk = rows[i:i + seq]
                if not all((d / r["file"]).exists() for r in chunk):
                    continue
                frames = [norm(cv2.imread(str(d / r["file"]))) for r in chunk]
                actions = torch.tensor([[float(r["dpan"]) / 12.0, float(r["dtilt"]) / 12.0] for r in chunk], dtype=torch.float32)
                phases = [r["phase"] for r in chunk]
                self.sequences.append((torch.stack(frames), actions, phases, name))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


class TemporalWorld(nn.Module):
    def __init__(self, z_dim: int = 128, gated: bool = False):
        super().__init__()
        self.gated = gated
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 8 * 8, z_dim), nn.Tanh(),
        )
        self.rnn = nn.GRUCell(z_dim + 2, z_dim)
        self.dec = nn.Sequential(
            nn.Linear(z_dim, z_dim), nn.ReLU(),
            nn.Linear(z_dim, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, frames, actions):
        B, T = frames.shape[:2]
        h = torch.zeros(B, self.rnn.hidden_size, device=frames.device)
        hs, recons, zs = [], [], []
        for t in range(T):
            z = self.enc(frames[:, t])
            # reconstruction must come from z (single-frame path),
            # otherwise h collapses to a constant that satisfies recon
            # with an average image.
            recon = self.dec(z)
            recons.append(recon)
            zs.append(z)
            h_new = self.rnn(torch.cat([z.detach(), actions[:, t]], dim=1), h)
            if self.gated:
                # one-variable experiment: trust old state when input is hard
                # to reconstruct (occluded / anomalous).
                e = ((recon - frames[:, t]) ** 2).mean(dim=(1, 2, 3))
                gate = torch.exp(-10.0 * e.detach()).unsqueeze(1)
                h = gate * h_new + (1.0 - gate) * h
            else:
                h = h_new
            hs.append(h)  # post-update memory: includes frame t
        return torch.stack(hs, 1), torch.stack(recons, 1), torch.stack(zs, 1)


def loss_epoch(model, batch, device, train=True, opt=None):
    frames, actions, phases, names = batch
    frames, actions = frames.to(device), actions.to(device)
    hs, recons, zs = model(frames, actions)
    recon_loss = nn.functional.mse_loss(recons, frames)
    # latent dynamics: h_t should predict z_{t+1} (target detached so the
    # model cannot make z easier to predict instead of remembering).
    dyn = torch.tensor(0.0, device=device)
    for t in range(hs.shape[1] - 1):
        dyn = dyn + nn.functional.mse_loss(hs[:, t], zs[:, t + 1].detach())
    dyn = dyn / max(1, hs.shape[1] - 1)
    loss = recon_loss + 0.5 * dyn
    if train:
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach()), float(recon_loss.detach()), float(dyn.detach()), 0.0


def run_epoch(model, loader, device, opt=None, train=True):
    model.train() if train else model.eval()
    vals = []
    for batch in loader:
        frames, actions, phases, names = batch
        v = loss_epoch(model, (frames, actions, phases, names), device, train, opt)
        vals.append(v)
    return np.mean(vals, axis=0)


def collate(batch):
    frames = torch.stack([b[0] for b in batch])
    actions = torch.stack([b[1] for b in batch])
    return frames, actions, [b[2] for b in batch], [b[3] for b in batch]


def evaluate_persistence(model, run_name: str, device):
    """Full-run rollout: GRU state carries across the WHOLE episode (no window reset).

    Null control: EMA of z (pure smoothing, no memory). If the GRU does not beat
    EMA during a long occlusion, its 'memory' is only a low-pass filter.
    """
    d = DATA / run_name
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    frames = torch.stack([norm(cv2.imread(str(d / r["file"]))) for r in rows]).unsqueeze(0).to(device)
    actions = torch.tensor([[float(r["dpan"]) / 12.0, float(r["dtilt"]) / 12.0] for r in rows],
                           dtype=torch.float32).unsqueeze(0).to(device)
    phases = [r["phase"] for r in rows]
    model.eval()
    with torch.no_grad():
        hs, recons, zs = model(frames, actions)
    h = hs[0].cpu(); z = zs[0].cpu(); recon = recons[0].cpu(); frames_c = frames[0].cpu()

    occl = [i for i, p in enumerate(phases) if p == "occluded"]
    start = min(occl) if occl else len(phases) // 2
    end = max(occl) if occl else start

    def dist(v, ref):
        return (1 - torch.nn.functional.cosine_similarity(v, ref.unsqueeze(0), dim=1)).numpy()

    ref_h = h[:start].mean(0); ref_z = z[:start].mean(0)
    hd = dist(h, ref_h); zd = dist(z, ref_z)

    ema = {}
    for decay in (0.5, 0.9, 0.99):
        e = torch.zeros_like(z[0]); seq = []
        for t in range(z.shape[0]):
            e = decay * z[t] + (1 - decay) * e
            seq.append(e.clone())
        ema[decay] = dist(torch.stack(seq), ref_z)

    before_m = np.arange(len(phases)) < start
    occl_m = np.array([p == "occluded" for p in phases])
    after_m = np.array([p == "visible" and i > end for i, p in enumerate(phases)])

    def seg(arr, m):
        return float(np.mean(arr[m])) if m.any() else None

    metrics = {
        "occlusion_frames": [start, end],
        "occlusion_len": end - start + 1,
        "gru": {"before": seg(hd, before_m), "occluded": seg(hd, occl_m), "after": seg(hd, after_m)},
        "single_frame": {"before": seg(zd, before_m), "occluded": seg(zd, occl_m), "after": seg(zd, after_m)},
        "ema_0.5": {"before": seg(ema[0.5], before_m), "occluded": seg(ema[0.5], occl_m), "after": seg(ema[0.5], after_m)},
        "ema_0.9": {"before": seg(ema[0.9], before_m), "occluded": seg(ema[0.9], occl_m), "after": seg(ema[0.9], after_m)},
        "ema_0.99": {"before": seg(ema[0.99], before_m), "occluded": seg(ema[0.99], occl_m), "after": seg(ema[0.99], after_m)},
        "reconstruction_mse": float(nn.functional.mse_loss(recon, frames_c)),
        "note": "full-rollout GRU vs single-frame z vs EMA(z); occlusion never seen in training",
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(hd, label="GRU (carried state)", color="#2a9d8f", linewidth=2)
    ax.plot(zd, label="single-frame z", color="#8d99ae", linewidth=1)
    for decay, c in zip((0.5, 0.9, 0.99), ("#ef9f27", "#e76f51", "#ba7517")):
        ax.plot(ema[decay], label=f"EMA {decay}", color=c, linewidth=1, alpha=0.8)
    ax.axvspan(start, end, color="orange", alpha=0.2, label="occluded")
    ax.set_xlabel("frame"); ax.set_ylabel("cosine distance to pre-occlusion")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "persistence_curve.png", dpi=170); plt.close(fig)

    picks = [max(0, start - 5), (start + end) // 2, min(len(frames_c) - 1, end + 5)]
    ims = []
    for idx in picks:
        actual = ((frames_c[idx].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        pred = ((recon[idx].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        ims.append(np.hstack([actual, pred]))
    cv2.imwrite(str(OUT / "persistence_samples.png"), cv2.cvtColor(np.vstack(ims), cv2.COLOR_RGB2BGR))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--eval", action="store_true", help="load checkpoint, skip training")
    ap.add_argument("--gated", action="store_true", help="protect state from hard-to-reconstruct input")
    args = ap.parse_args()
    train_runs = ["e21_self_002", "e21_external_001", "e21_handheld_001"]
    test_run = "e21b_consistent_002"
    ckpt = OUT / (("temporal_world_gated_v2.pt") if args.gated else ("temporal_world_v2.pt"))
    model = TemporalWorld(gated=args.gated).to(DEVICE)
    if args.eval:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print("loaded checkpoint", ckpt)
    else:
        ds = SeqDataset(train_runs)
        print("train sequences", len(ds), "device", DEVICE)
        loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        history = []
        for ep in range(args.epochs):
            v = run_epoch(model, loader, DEVICE, opt, True)
            print(f"epoch {ep+1}: loss {v[0]:.4f} recon {v[1]:.4f} dyn {v[2]:.4f}")
            history.append(v.tolist())
        torch.save(model.state_dict(), ckpt)
        (ckpt.parent / (ckpt.stem + "_history.json")).write_text(json.dumps(history), encoding="utf-8")
    metrics = evaluate_persistence(model, test_run, DEVICE)
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
