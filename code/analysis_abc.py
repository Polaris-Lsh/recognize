r"""A/B/C 数据集主分析（预注册：A≈C > B；描述子=重现自监督，位置特异）。

训练：A 类 PASS 轮的 遮前↔揭幕 patch（笔=同一物体）。
测试：held-out A（WARN）、C、B（PASS）。
相位自适应取窗（bench 数据帧数不齐）。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
TRAIN_A = ["A5", "A7", "A9", "A11"]
TEST_A = ["A1", "A2", "A4", "A6", "A8", "A10", "A12", "A13", "A14"]
TEST_C = ["C1", "C2", "C3", "C4"]
TEST_B = ["B3", "B4", "B6", "B10", "B11", "B12", "B13", "B14", "B16"]  # B15 判为无效（笔没移出），已作废
PS = 32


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


def load(run):
    d = DATA / run
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    return d, rows


def phase_windows(rows):
    occ = [i for i, r in enumerate(rows) if r["phase"] == "occluded"]
    if len(occ) < 5:
        return None
    cs, ce = min(occ), max(occ) + 1
    pre = list(range(max(0, cs - 15), cs))
    rev = list(range(ce, min(len(rows), ce + 15)))
    return pre, occ, rev


def med(d, idxs):
    # 保存保留原画；分析统一到旧 A/B/C 数据的工作尺寸，避免跨分辨率泄漏。
    ims = []
    for i in idxs:
        im = cv2.imread(str(d / f"frames/{int(i):06d}.jpg"))
        if im is None:
            raise ValueError(f"缺帧或无法读取: {d / f'frames/{int(i):06d}.jpg'}")
        if im.shape[:2] != (240, 320):
            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        ims.append(im)
    return np.median(np.stack(ims), axis=0).astype(np.uint8)


def peak(pre, occ):
    diff = cv2.absdiff(occ, pre).mean(2)
    diff = cv2.GaussianBlur(diff, (11, 11), 0)
    y, x = np.unravel_index(np.argmax(diff), diff.shape)
    return x, y


def patches(img, cx, cy, n=12, jitter=6, seed=0):
    rng = np.random.RandomState(seed)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = g.shape
    out = []
    for _ in range(n):
        x = int(np.clip(cx + rng.randint(-jitter, jitter + 1), PS // 2, w - PS // 2))
        y = int(np.clip(cy + rng.randint(-jitter, jitter + 1), PS // 2, h - PS // 2))
        out.append(g[y - PS // 2:y + PS // 2, x - PS // 2:x + PS // 2])
    return torch.tensor(np.stack(out)).unsqueeze(1)


def bg_patches(img, n=12, seed=1):
    rng = np.random.RandomState(seed)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = g.shape
    out = []
    for _ in range(n):
        x = rng.randint(PS // 2, w - PS // 2); y = rng.randint(PS // 2, h - PS // 2)
        out.append(g[y - PS // 2:y + PS // 2, x - PS // 2:x + PS // 2])
    return torch.tensor(np.stack(out)).unsqueeze(1)


def prep(run, n=12, seed=0):
    d, rows = load(run)
    w = phase_windows(rows)
    if w is None:
        return None
    pre_i, occ_i, rev_i = w
    pre, occ, rev = med(d, pre_i), med(d, occ_i[len(occ_i)//3:2*len(occ_i)//3] or occ_i), med(d, rev_i)
    cx, cy = peak(pre, occ)
    return patches(pre, cx, cy, n, seed=seed), patches(rev, cx, cy, n, seed=seed + 1), bg_patches(pre, n, seed=seed + 2)


def main():
    torch.manual_seed(0)
    enc = Enc()
    opt = torch.optim.Adam(enc.parameters(), lr=2e-3)
    A_, B_, N_ = [], [], []
    for k, r in enumerate(TRAIN_A):
        p = prep(r, seed=10 * k)
        if p is None: continue
        A_.append(p[0]); B_.append(p[1]); N_.append(p[2])
    A_, B_, N_ = torch.cat(A_), torch.cat(B_), torch.cat(N_)
    for ep in range(250):
        za, zb, zn = enc(A_), enc(B_), enc(N_)
        logits = za @ torch.cat([zb, zn]).T
        loss = F.cross_entropy(logits / 0.1, torch.arange(len(za)))
        opt.zero_grad(); loss.backward(); opt.step()

    def sim_run(r):
        p = prep(r, seed=99)
        if p is None:
            return None
        with torch.no_grad():
            return round(float((enc(p[0]) * enc(p[1])).sum(1).mean()), 3)

    res = {"train_A": TRAIN_A, "A": {}, "C": {}, "B": {}}
    for r in TEST_A:
        res["A"][r] = sim_run(r)
    for r in TEST_C:
        res["C"][r] = sim_run(r)
    for r in TEST_B:
        res["B"][r] = sim_run(r)

    def avg(dd):
        v = [x for x in dd.values() if x is not None]
        return round(float(np.mean(v)), 3), len(v)

    a_m, a_n = avg(res["A"]); c_m, c_n = avg(res["C"]); b_m, b_n = avg(res["B"])
    res["summary"] = {
        "A_mean": a_m, "A_n": a_n,
        "C_mean": c_m, "C_n": c_n,
        "B_mean": b_m, "B_n": b_n,
        "AC_over_B": round(min(a_m, c_m) - b_m, 3),
        "prediction_AC_gt_B": bool(a_m > b_m and c_m > b_m),
        "A_vs_C_diff": round(abs(a_m - c_m), 3),
    }
    (OUT / "analysis_abc.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
