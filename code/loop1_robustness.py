r"""环1 全量失败归因的可排除项：时窗检测 + 敏感性扫描。

排除项：
  F3 时窗错位（用户反应延迟）→ 自动检测真实遮挡窗
  F6 揭幕窗含残留手 → 揭幕窗滑动扫描
  F5 自动曝光漂移 → 直方图配平开关
  F11 掩码阈值随意 → 百分位扫描
  F12 度量随意 → absdiff/NCC 双度量
输出：效应方向在多少比例的配置下成立。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
CONS = ["e21b_consistent_002", "e21b_consistent_003", "e21b_consistent_004"]
VIOL = ["e21b_violation_001", "e21b_violation_002", "e21b_violation_003"]


def med_frame(d, a, b):
    ims = [cv2.imread(str(d / f"frames/{i:06d}.jpg")) for i in range(a, b)]
    return np.median(np.stack(ims), axis=0).astype(np.uint8)


def align_to(ref, img):
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(r, g, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5))
        return cv2.warpAffine(img, warp, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REFLECT)
    except cv2.error:
        (dx, dy), _ = cv2.phaseCorrelate(r, g)
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]),
                              (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REFLECT)


def illum_norm(img, ref):
    out = img.copy()
    for c in range(3):
        s, d = np.histogram(img[:, :, c], 256, [0, 255])[0], np.histogram(ref[:, :, c], 256, [0, 255])[0]
        cs, cd = np.cumsum(s) / s.sum(), np.cumsum(d) / d.sum()
        lut = np.interp(cs, cd, np.arange(256)).astype(np.uint8)
        out[:, :, c] = lut[img[:, :, c]]
    return out


def detect_occl_window(d):
    """真实遮挡窗：帧到 pre 中值的差异高于阈值的最长连续段（名义 100-170 附近）。"""
    pre = med_frame(d, 50, 70)
    gp = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diffs = []
    for i in range(80, 200):
        im = cv2.imread(str(d / f"frames/{i:06d}.jpg"))
        diffs.append(float(np.abs(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) - gp).mean()))
    diffs = np.array(diffs)
    thr = np.percentile(diffs, 60)
    on = diffs > thr
    best, cur = (0, 0), (0, 0)
    for i, v in enumerate(on):
        cur = (cur[0], i) if v else (i + 1, i + 1)
        if cur[1] - cur[0] > best[1] - best[0]:
            best = cur
    return 80 + best[0], 80 + best[1]


def score(name, occ, rev_win, pct, illum):
    d = DATA / name
    pre = med_frame(d, 50, 70)
    occ_m = med_frame(d, max(occ[0], 80), max(occ[1], occ[0] + 5))
    rev = med_frame(d, rev_win[0], rev_win[1])
    if illum:
        occ_m, rev = illum_norm(occ_m, pre), illum_norm(rev, pre)
    occ_a, rev_a = align_to(pre, occ_m), align_to(pre, rev)
    d_occ = cv2.absdiff(occ_a, pre).mean(2)
    mask = (d_occ > max(np.percentile(d_occ, pct), 3.0)).astype(np.uint8)
    mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
    bg = (1 - mask).astype(np.uint8)
    d_rev = cv2.absdiff(rev_a, pre).mean(2)

    def mean_in(x, m):
        sel = m.astype(bool)
        return float(x[sel].mean()) if sel.any() else 0.0

    gpre = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grev = cv2.cvtColor(rev_a, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def ncc(m):
        x, y = gpre[m.astype(bool)].astype(np.float32), grev[m.astype(bool)].astype(np.float32)
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))
    return {
        "abs_balanced": (mean_in(d_rev, bg) - mean_in(d_rev, mask)),
        "ncc_balanced": (ncc(bg) - ncc(mask)),
    }


def main():
    windows = {n: detect_occl_window(DATA / n) for n in CONS + VIOL}
    configs, rows = [], []
    for pct in (75, 85, 90, 95):
        for rev in [(170, 185), (185, 205), (195, 215)]:
            for illum in (False, True):
                for metric in ("abs_balanced", "ncc_balanced"):
                    cv_, vv = [], []
                    for n in CONS:
                        cv_.append(score(n, windows[n], rev, pct, illum)[metric])
                    for n in VIOL:
                        vv.append(score(n, windows[n], rev, pct, illum)[metric])
                    eff = float(np.mean(vv) - np.mean(cv_))
                    rows.append({"pct": pct, "reveal": rev, "illum": illum, "metric": metric,
                                 "cons": round(float(np.mean(cv_)), 3), "viol": round(float(np.mean(vv)), 3),
                                 "effect": round(eff, 3), "positive": eff > 0})
    pos = sum(r["positive"] for r in rows)
    out = {
        "detected_occl_windows": {k: v for k, v in windows.items()},
        "n_configs": len(rows), "positive_fraction": pos / len(rows),
        "effect_range": [min(r["effect"] for r in rows), max(r["effect"] for r in rows)],
        "median_effect": float(np.median([r["effect"] for r in rows])),
        "rows": rows,
    }
    (OUT / "loop1_robustness.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("detected_occl_windows", "n_configs", "positive_fraction", "effect_range", "median_effect")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
