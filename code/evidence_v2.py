r"""证据原语 v2：可见性证据 → 冻结/释放 → 归因（环1 的 c 传感器）。

设计（吸取 F19 教训，不再找"最长段"）：
  锚点 = belief（遮挡前稳定态，run 开头）
  e_t = 帧与 belief 的匹配（证据）
  下陷(dip) = e 显著下降 → 进入"被挡/异物"态，belief 冻结
  释放 = 离开该异物态（异物态自身消退），不论 e 是否回升
  归因：释放后 e 回升 → c=遮挡（belief 保持）；e 仍低 → c=世界变（惊讶）
评估：段界对照真实 phase（仅作验证），记分牌 B>A≈C。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from analysis_abc import Enc, prep, TRAIN_A
import torch.nn.functional as F

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
GROUPS = {
    "A": ["A5", "A7", "A9", "A11", "A1", "A2", "A4", "A6", "A8", "A10", "A12", "A13", "A14"],
    "C": ["C1", "C2", "C3", "C4"],
    "B": ["B3", "B4", "B6", "B10", "B11", "B12", "B13", "B14", "B16"],
}
PS = 32


def cos(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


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


def run_machine(enc, run):
    d = DATA / run
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    imgs = [cv2.imread(str(d / r["file"])) for r in rows]
    g = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for i in imgs])
    T = len(g)
    var = cv2.GaussianBlur(g.var(0), (11, 11), 0)
    y, x = np.unravel_index(np.argmax(var), var.shape)

    def patch(t):
        p = g[t, max(0, y - PS // 2):y + PS // 2, max(0, x - PS // 2):x + PS // 2]
        return cv2.copyMakeBorder(p, 0, max(0, PS - p.shape[0]), 0, max(0, PS - p.shape[1]),
                                  cv2.BORDER_REPLICATE)[:PS, :PS]
    P = [patch(t) for t in range(T)]

    # belief = run 开头稳定态（协议保证开头物体可见）
    k = max(3, T // 6)
    bpatch = np.mean(P[:k], axis=0)
    e = np.array([cos(p, bpatch) for p in P])

    e_pre = float(np.median(e[:k]))
    # dip 起点 = 证据显著低于前水平
    thr = e_pre - 0.15
    below = e < thr
    dip_start = int(np.argmax(below)) if below.any() else None
    if dip_start is None:
        return {"run": run, "status": "no_dip"}
    # 异物态 = dip 中证据最低的帧
    trough = dip_start + int(np.argmin(e[dip_start:]))
    intruder = P[trough]
    # 释放 = 离开异物态（异物自身消退），不看 e 是否回升
    release = None
    for t in range(trough + 1, T):
        if cos(P[t], intruder) < 0.5:
            release = t
            break
    if release is None:
        release = T - 1
    with torch.no_grad():
        def emb(p):
            return enc(torch.tensor(p).float().unsqueeze(0).unsqueeze(0))[0]
        sim_rel = float((emb(bpatch) * emb(P[release])).sum())
        sim_trough = float((emb(bpatch) * emb(P[trough])).sum())
    recovered = sim_rel > 0.6
    out = {
        "run": run, "dip_start": dip_start, "trough": trough, "release": release,
        "e_pre": round(e_pre, 3), "e_release": round(float(e[release]), 3),
        "sim_trough": round(sim_trough, 3), "sim_release": round(sim_rel, 3),
        "surprise": round(1.0 - sim_rel, 3),
        "c": "occluded (belief held)" if recovered else "world-change (surprise)",
    }
    # 段界精度（对照真实 phase，仅验证）
    occ = [i for i, r in enumerate(rows) if r["phase"] == "occluded"]
    if occ:
        t0, t1 = min(occ), max(occ) + 1
        out["seg_err_start"] = dip_start - t0
        out["seg_err_end"] = release - t1
    return out


def main():
    enc = train_desc()
    res = {"runs": {}, "groups": {}}
    seg_ok = 0; seg_n = 0
    for grp, runs in GROUPS.items():
        surps = []
        for r in runs:
            out = run_machine(enc, r)
            res["runs"][r] = out
            if "surprise" in out:
                surps.append(out["surprise"])
            if "seg_err_start" in out:
                seg_n += 1
                if abs(out["seg_err_start"]) <= 6 and abs(out["seg_err_end"]) <= 6:
                    seg_ok += 1
        res["groups"][grp] = {"n": len(surps),
                              "surprise_mean": round(float(np.mean(surps)), 3),
                              "surprise_std": round(float(np.std(surps)), 3),
                              "per_run": [res["runs"][r]["surprise"] for r in runs if "surprise" in res["runs"][r]]}
    a, c, b = (res["groups"][g]["surprise_mean"] for g in ("A", "C", "B"))
    res["scoreboard"] = {"A": a, "C": c, "B": b,
                         "verdict": "B>A≈C ✓" if (b > a and b > c) else "NOT (B>A≈C)",
                         "A≈C": abs(a - c) < 0.15}
    res["segmentation"] = {"within_6f_of_truth": f"{seg_ok}/{seg_n}"}
    (OUT / "evidence_v2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = ["A pen-back", "C control", "B pen-gone"]
    cols = ["#2a9d8f", "#85B7eb", "#e76f51"]
    axes[0].bar(names, [a, c, b], color=cols)
    for i, v in enumerate([a, c, b]):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")
    axes[0].set_ylabel("surprise"); axes[0].set_title(f"evidence v2 scoreboard: {res['scoreboard']['verdict']}")
    ex = ["A5", "B16"]
    for r, col in zip(ex, cols):
        if r in res["runs"] and "dip_start" in res["runs"][r]:
            o = res["runs"][r]
            axes[1].scatter([o["dip_start"], o["release"]], [0, 1], color=col, s=60, label=r)
            axes[1].plot([o["dip_start"], o["release"]], [0, 1], color=col, alpha=0.5)
    axes[1].set_xlabel("frame"); axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["dip", "release"])
    axes[1].set_title(f"detected events (seg within 6f: {res['segmentation']['within_6f_of_truth']})")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "evidence_v2_scoreboard.png", dpi=170)
    print(json.dumps({"scoreboard": res["scoreboard"], "groups": res["groups"],
                      "segmentation": res["segmentation"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
