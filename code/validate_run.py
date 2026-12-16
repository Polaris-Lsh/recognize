r"""数据验证器：实验存完后先过这一关，PASS 才进分析。

检查：
  S1 结构：index.csv / 遮挡相位 / COVER 事件存在
  S2 遮挡真实：遮挡段与可见段亮度/边缘显著不同
  S3 操纵正确（按 run-id 前缀）：
     A*/C* → 揭幕后原物仍在（掩码区变化 ≈ 背景变化）
     B*    → 笔被移走（掩码区变化 > 2× 背景变化）
用法：python code/validate_run.py [run_id ...]   （缺省=全部 bench run）
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

DATA = Path("data/experiments")


def med(d, idxs):
    # 原片可为主动采集的原生 1080p；验证仍在旧协议的工作尺寸上进行。
    ims = []
    for i in idxs:
        im = cv2.imread(str(d / f"frames/{i:06d}.jpg"))
        if im is None:
            raise ValueError(f"缺帧或无法读取: {d / f'frames/{i:06d}.jpg'}")
        if im.shape[:2] != (240, 320):
            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        ims.append(im)
    return np.median(np.stack(ims), axis=0).astype(np.uint8)


def check(run):
    d = DATA / run
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    n = len(rows)
    notes, verdict = [], "PASS"
    phases = [r["phase"] for r in rows]
    vis = [i for i, p in enumerate(phases) if p == "visible"]
    occ = [i for i, p in enumerate(phases) if p == "occluded"]
    rev = [i for i in vis if i > (max(occ) if occ else -1)]
    if not occ or len(occ) < 5:
        return "FAIL", n, ["S1: 无有效遮挡相位/事件"]
    pre = [i for i in vis if i < min(occ)][:max(10, len(occ) // 2)]

    # S2 occlusion real
    v, o = med(d, pre), med(d, occ)
    b_v, b_o = float(v.mean()), float(o.mean())
    e_v = cv2.Laplacian(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
    e_o = cv2.Laplacian(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
    if abs(b_v - b_o) < 2 and abs(e_v - e_o) / max(e_v, 1) < 0.05:
        verdict = "FAIL"; notes.append(f"S2: 遮挡不明显（Δ亮度{abs(b_v-b_o):.1f} Δ边缘{abs(e_v-e_o)/max(e_v,1):.2f}）")
    else:
        notes.append(f"S2 ok（Δ亮度{abs(b_v-b_o):.1f}）")

    # S3 manipulation
    if rev and pre:
        r = med(d, rev[-max(10, len(rev) // 3):])
        diff = cv2.absdiff(r, v).mean(2)
        peak = cv2.GaussianBlur(diff, (11, 11), 0)
        y, x = np.unravel_index(np.argmax(peak), peak.shape)
        w = 40
        mm = np.zeros_like(diff, bool)
        mm[max(0, y - w):y + w, max(0, x - w):x + w] = True
        bgm = ~mm
        ratio = float(diff[mm].mean() / max(1e-6, diff[bgm].mean()))
        prefix = "B" if ("violation" in run.lower() or run[:1].upper() == "B") else ("A" if run[:1].upper() == "A" else "C")
        if prefix == "B":
            if ratio < 2.0:
                verdict = "FAIL"; notes.append(f"S3: B类笔未移出（掩码/背景={ratio:.2f} <2）")
            else:
                notes.append(f"S3 ok（B类移出，掩码/背景={ratio:.2f}）")
        else:
            if ratio > 3.0:
                verdict = "WARN" if verdict == "PASS" else verdict
                notes.append(f"S3: A/C类物体可能动了（掩码/背景={ratio:.2f} >3）")
            else:
                notes.append(f"S3 ok（A/C物体在位，掩码/背景={ratio:.2f}）")
    else:
        verdict = "FAIL"; notes.append("S3: 缺揭幕段")
    return verdict, n, notes


def main():
    runs = sys.argv[1:] or sorted(
        [p.name for p in DATA.glob("A*")] + [p.name for p in DATA.glob("B*")] + [p.name for p in DATA.glob("C*")]
    )
    if not runs:
        runs = sorted([p.name for p in DATA.glob("e21b_*")])
    bad = 0
    for run in runs:
        if not (DATA / run / "index.csv").exists():
            print(f"{run:28s} FAIL  缺 index.csv"); bad += 1; continue
        v, n, notes = check(run)
        if v != "PASS":
            bad += 1
        print(f"{run:28s} {v:4s} n={n:4d}  " + " | ".join(notes))
    print(f"\n{'PASS' if bad == 0 else 'GATE FAIL'}: {len(runs) - bad}/{len(runs)} 通过" +
          ("  → 数据可用，进分析" if bad == 0 else "  → 修复/重采后再分析"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
