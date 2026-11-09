r"""统一机器 v1：belief+证据门控+惊讶（一条原语：归因化信念修正）。

无标签运行：机器自己从内容发现 遮挡(covered)/释放(release)，
belief 冻结于遮挡前，揭幕失配=惊讶。记分牌：A≈C < B。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from analysis_abc import Enc, TRAIN_A, prep  # 描述子训练沿用

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
GROUPS = {
    "A": ["A5", "A7", "A9", "A11", "A1", "A2", "A4", "A6", "A8", "A10", "A12", "A13", "A14"],
    "C": ["C1", "C2", "C3", "C4"],
    "B": ["B3", "B4", "B6", "B10", "B11", "B12", "B13", "B14", "B16"],
}
CLEAN_A = set(TRAIN_A)


def train_desc():
    torch.manual_seed(0)
    enc = Enc(); opt = torch.optim.Adam(enc.parameters(), lr=2e-3)
    A_, B_, N_ = [], [], []
    for k, r in enumerate(TRAIN_A):
        p = prep(r, seed=10 * k)
        A_.append(p[0]); B_.append(p[1]); N_.append(p[2])
    A_, B_, N_ = torch.cat(A_), torch.cat(B_), torch.cat(N_)
    for ep in range(250):
        za, zb, zn = enc(A_), enc(B_), enc(N_)
        loss = F.cross_entropy(za @ torch.cat([zb, zn]).T / 0.1, torch.arange(len(za)))
        opt.zero_grad(); loss.backward(); opt.step()
    return enc


def cos(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def machine_run(enc, run):
    d = DATA / run
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    imgs = [cv2.imread(str(d / r["file"])) for r in rows]
    g = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for im in imgs])
    # 位置发现（无标签）：全程方差最大的点 = 事件发生的物体位
    var = g.var(0)
    var = cv2.GaussianBlur(var, (11, 11), 0)
    y, x = np.unravel_index(np.argmax(var), var.shape)
    PS = 32
    def patch(t):
        p = g[t, max(0, y - PS // 2):y + PS // 2, max(0, x - PS // 2):x + PS // 2]
        if p.shape[0] != PS or p.shape[1] != PS:
            p = cv2.copyMakeBorder(p, 0, max(0, PS - p.shape[0]), 0, max(0, PS - p.shape[1]),
                                   cv2.BORDER_REPLICATE)[:PS, :PS]
        return p
    T = len(g)
    P = [patch(t) for t in range(T)]
    def longest_stretch(mask):
        best = (0, 0); cur = (0, 0)
        for t, v in enumerate(mask):
            cur = (cur[0], t + 1) if v else (t + 1, t + 1)
            if cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        return best

    # 全局候选扫描 + 瞬态优先：遮挡态是中途出现、中途消失的（不像"笔没了"持续到结尾）
    best = (0, 0); covered = None
    best_key = None
    for occ_t in range(T):
        state = P[occ_t]
        for thr in (0.5, 0.6):
            m = np.array([cos(p, state) > thr for p in P])
            st = longest_stretch(m)
            ln = st[1] - st[0]
            if ln < 3:
                continue
            transient = st[0] > 1 and st[1] < T - 2
            key = (1 if transient else 0, ln)
            if best_key is None or key > best_key:
                best_key, best, covered = key, st, m
    cs, ce = best
    if ce - cs < 3:
        return None
    # 释放 = 遮挡段结束后首个连续可见帧
    rel = ce
    while rel < T and covered[rel]:
        rel += 1
    if rel >= T - 1:
        return None
    # belief = 遮挡前可见态（冻结）
    pre_idx = list(range(max(0, cs - 5), cs)) or [0]
    rel_idx = list(range(rel, min(T, rel + 3))) or [T - 1]
    bpatch = np.mean([P[t] for t in pre_idx], axis=0)
    rpatch = np.mean([P[t] for t in rel_idx], axis=0)
    # 描述子惊讶
    with torch.no_grad():
        def emb(p):
            x = torch.tensor(p).float().unsqueeze(0).unsqueeze(0)
            return enc(x)[0]
        sim = float((emb(bpatch) * emb(rpatch)).sum())
    surprise = 1.0 - sim
    return {"run": run, "group": run[0], "cover": [cs, ce], "release": rel,
            "surprise": round(surprise, 3), "sim": round(sim, 3),
            "held_frames": ce - cs,
            "timeline": {"covered": covered.astype(int).tolist(),
                         "evidence": [round(cos(p, bpatch), 3) for p in P]}}


def main():
    enc = train_desc()
    res = {"runs": {}, "group_stats": {}}
    for grp, runs in GROUPS.items():
        surps = []
        for r in runs:
            out = machine_run(enc, r)
            if out is None:
                continue
            res["runs"][r] = out
            surps.append(out["surprise"])
        res["group_stats"][grp] = {
            "n": len(surps), "surprise_mean": round(float(np.mean(surps)), 3),
            "surprise_std": round(float(np.std(surps)), 3),
            "per_run": [res["runs"][r]["surprise"] for r in runs if r in res["runs"]],
        }
    a = res["group_stats"]["A"]["surprise_mean"]
    c = res["group_stats"]["C"]["surprise_mean"]
    b = res["group_stats"]["B"]["surprise_mean"]
    res["scoreboard"] = {
        "prediction_B_gt_A": b > a, "prediction_B_gt_C": b > c,
        "A≈C": abs(a - c) < 0.15, "verdict": "B>A≈C" if (b > a and b > c) else "NOT (B>A≈C)",
    }
    (OUT / "machine_v1.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

    # 图：记分牌 + 时间线示例
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    gs = res["group_stats"]
    names = ["A pen-back", "C control", "B pen-gone"]
    keys = ["A", "C", "B"]
    axes[0].bar(names, [gs[k]["surprise_mean"] for k in keys],
                yerr=[gs[k]["surprise_std"] for k in keys],
                color=["#2a9d8f", "#85B7eb", "#e76f51"], capsize=5)
    axes[0].set_ylabel("surprise (1 - descriptor match)")
    axes[0].set_title("machine v1 scoreboard  (prediction: B > A≈C)")
    for k, nm in zip(keys, names):
        axes[0].text(keys.index(k), gs[k]["surprise_mean"] + 0.02,
                     f"{gs[k]['surprise_mean']:.2f} (n={gs[k]['n']})", ha="center", fontsize=8)
    # 示例时间线
    ex_a = next((r for r in GROUPS["A"] if r in res["runs"]), None)
    ex_b = next((r for r in GROUPS["B"] if r in res["runs"]), None)
    for r, col, lbl in [(ex_a, "#2a9d8f", "A: pen back"), (ex_b, "#e76f51", "B: pen gone")]:
        if r is None:
            continue
        tl = res["runs"][r]["timeline"]
        ev = tl["evidence"]
        axes[1].plot(ev, color=col, label=lbl)
        cs = res["runs"][r]["cover"]
        axes[1].axvspan(cs[0], cs[1], color="orange", alpha=0.15)
        axes[1].axvline(res["runs"][r]["release"], color=col, linestyle="--", alpha=0.7)
    axes[1].set_xlabel("frame"); axes[1].set_ylabel("evidence (match to held belief)")
    axes[1].set_title("hold/release timeline (shaded=covered, dashed=release)")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "machine_v1_scoreboard.png", dpi=170)
    print(json.dumps({"scoreboard": res["scoreboard"], "group_stats": res["group_stats"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
