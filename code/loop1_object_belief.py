r"""环1 第二步 v2：物体加权信念（涌现掩码 + 内容匹配 + 背景配平）。

掩码（无标签）：ECC 补偿自运动后，遮挡改变了的像素 = 事件涌现的物体区域。
惊讶 = 背景配平的内容失配：(1-NCC_mask) - (1-NCC_bg) = NCC_bg - NCC_mask。
预测（预注册）：violation 的配平失配 > consistent（笔没了 vs 笔回来）。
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
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REFLECT)


def ncc(a, b, m):
    x = a[m.astype(bool)].astype(np.float32).ravel()
    y = b[m.astype(bool)].astype(np.float32).ravel()
    if x.size < 50:
        return 0.0
    x, y = x - x.mean(), y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9)
    return float((x * y).sum() / den)


def analyze(name):
    d = DATA / name
    pre = med_frame(d, 50, 70)
    occ = med_frame(d, 110, 130)
    rev = med_frame(d, 175, 195)
    occ_a, rev_a = align_to(pre, occ), align_to(pre, rev)
    d_occ = cv2.absdiff(occ_a, pre).mean(2)

    thr = np.percentile(d_occ, 90)
    mask = (d_occ > max(thr, 3.0)).astype(np.uint8)
    mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)),
                      np.ones((5, 5), np.uint8))
    bg = (1 - mask).astype(np.uint8)

    g_pre = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_rev = cv2.cvtColor(rev_a, cv2.COLOR_BGR2GRAY).astype(np.float32)

    ncc_m, ncc_b = ncc(g_pre, g_rev, mask), ncc(g_pre, g_rev, bg)
    out = {
        "ncc_mask": ncc_m, "ncc_bg": ncc_b,
        "balanced_mismatch": float(ncc_b - ncc_m),   # 预注册主指标
        "mask_frac": float(mask.mean()),
    }
    vis = pre.copy()
    vis[mask.astype(bool)] = (0.2 * vis[mask.astype(bool)] + 0.8 * np.array([0, 210, 255])).astype(np.uint8)
    cv2.imwrite(str(OUT / f"mask_{name}.jpg"), vis)
    return out


def main():
    res = {"consistent": {}, "violation": {}}
    for label, names in [("consistent", CONS), ("violation", VIOL)]:
        for name in names:
            res[label][name] = analyze(name)

    def agg(d, key):
        v = [x[key] for x in d.values()]
        return {"mean": round(float(np.mean(v)), 3), "per_run": [round(x, 3) for x in v]}

    summary = {}
    for key in ("balanced_mismatch", "ncc_mask", "ncc_bg"):
        c, v = agg(res["consistent"], key), agg(res["violation"], key)
        summary[key] = {"consistent": c, "violation": v,
                        "effect": round(v["mean"] - c["mean"], 3),
                        "violation_gt_consistent": v["mean"] > c["mean"]}
    summary["prediction_holds"] = summary["balanced_mismatch"]["violation_gt_consistent"]
    res["summary"] = summary
    (OUT / "loop1_object_belief.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
