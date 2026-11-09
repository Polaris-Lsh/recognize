r"""甲·学习型物体描述子（重现自监督，iSEE 的 Gibson 原理）。

正样本 = consistent runs 中遮前 patch ↔ 揭幕 patch（笔回来=同一物体）；
负样本 = 同批其它 patch。训练只用 consistent-002/003；测试：
  held-out consistent-004（应高相似） vs violation×3（应低相似）。
预测（预注册）：sim(consistent-004) > mean sim(violation)。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
TRAIN = ["e21b_consistent_002", "e21b_consistent_003"]
TEST_CONS = ["e21b_consistent_004"]
TEST_VIOL = ["e21b_violation_001", "e21b_violation_002", "e21b_violation_003"]
PS = 32


def med_frame(d, a, b):
    ims = [cv2.imread(str(d / f"frames/{i:06d}.jpg")) for i in range(a, b)]
    return np.median(np.stack(ims), axis=0).astype(np.uint8)


def peak_point(d):
    pre, occ = med_frame(d, 50, 70), med_frame(d, 110, 130)
    diff = cv2.absdiff(occ, pre).mean(2)
    diff = cv2.GaussianBlur(diff, (11, 11), 0)
    y, x = np.unravel_index(np.argmax(diff), diff.shape)
    return x, y


def patches(img, cx, cy, n=16, jitter=8, seed=0):
    rng = np.random.RandomState(seed)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = g.shape
    out = []
    for _ in range(n):
        x = int(np.clip(cx + rng.randint(-jitter, jitter + 1), PS // 2, w - PS // 2))
        y = int(np.clip(cy + rng.randint(-jitter, jitter + 1), PS // 2, h - PS // 2))
        out.append(g[y - PS // 2:y + PS // 2, x - PS // 2:x + PS // 2])
    return torch.tensor(np.stack(out)).unsqueeze(1)  # (n,1,PS,PS)


def bg_patches(img, n=16, seed=1):
    rng = np.random.RandomState(seed)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = g.shape
    out = []
    for _ in range(n):
        x = rng.randint(PS // 2, w - PS // 2); y = rng.randint(PS // 2, h - PS // 2)
        out.append(g[y - PS // 2:y + PS // 2, x - PS // 2:x + PS // 2])
    return torch.tensor(np.stack(out)).unsqueeze(1)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 32))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def sim(enc, a, b):
    with torch.no_grad():
        return float((enc(a) * enc(b)).sum(1).mean())


def main():
    torch.manual_seed(0)
    enc = Enc()
    opt = torch.optim.Adam(enc.parameters(), lr=2e-3)

    # build training pairs
    A, B, N = [], [], []
    for k, name in enumerate(TRAIN):
        d = DATA / name
        cx, cy = peak_point(d)
        pre, rev = med_frame(d, 50, 70), med_frame(d, 175, 195)
        A.append(patches(pre, cx, cy, 16, seed=10 + k))
        B.append(patches(rev, cx, cy, 16, seed=20 + k))
        N.append(bg_patches(pre, 16, seed=30 + k))
    A, B, N = torch.cat(A), torch.cat(B), torch.cat(N)

    for ep in range(200):
        za, zb = enc(A), enc(B)
        pos = (za * zb).sum(1)
        neg = za @ torch.cat([zb, N and enc(N)]).T if False else za @ torch.cat([zb, enc(N)]).T
        loss = F.cross_entropy(neg / 0.1, torch.arange(len(za)))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 50 == 0:
            print(f"ep {ep} loss {loss.item():.3f}")

    res = {}
    for name in TEST_CONS + TEST_VIOL:
        d = DATA / name
        cx, cy = peak_point(d)
        pre, rev = med_frame(d, 50, 70), med_frame(d, 175, 195)
        res[name] = round(sim(enc, patches(pre, cx, cy, 16, seed=99), patches(rev, cx, cy, 16, seed=98)), 3)
    c = np.mean([res[n] for n in TEST_CONS])
    v = np.mean([res[n] for n in TEST_VIOL])
    out = {"sims": res, "cons_mean": round(float(c), 3), "viol_mean": round(float(v), 3),
           "effect": round(float(v - c), 3), "prediction_holds": bool(c > v)}
    (OUT / "loop1_descriptor.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
