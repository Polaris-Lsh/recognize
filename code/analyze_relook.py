r"""分析实验台自动回看：位姿闭环、门控分布和重现身份证据。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from analysis_abc import patches
from relook import DEVICE, OnlineEvidence

ROOT = Path(__file__).resolve().parents[1]


def identity_field(evidence, pre_frames, release_frames):
    import torch
    pre = np.median(np.stack(pre_frames), axis=0).astype(np.uint8)
    release = np.median(np.stack(release_frames), axis=0).astype(np.uint8)
    centers = [(x, y) for y in range(16, pre.shape[0] - 15, 16) for x in range(16, pre.shape[1] - 15, 16)]
    before, after = [], []
    for k, (x, y) in enumerate(centers):
        before.append(patches(pre, x, y, n=4, jitter=2, seed=1000 + k))
        after.append(patches(release, x, y, n=4, jitter=2, seed=2000 + k))
    with torch.no_grad():
        similarities = []
        for start in range(0, len(before), 32):
            a = torch.cat(before[start:start + 32]).to(DEVICE)
            b = torch.cat(after[start:start + 32]).to(DEVICE)
            similarities.extend((evidence.descriptor(a) * evidence.descriptor(b)).sum(1).reshape(-1, 4).mean(1).cpu().tolist())
    values = np.array(similarities)
    lowest = int(values.argmin())
    return {"min": float(values.min()), "q05": float(np.quantile(values, 0.05)),
            "q10": float(np.quantile(values, 0.1)), "median": float(np.median(values)),
            "min_center": list(centers[lowest]), "patches": len(values)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gate", default="data/results/E2.1/m1_gate_causal_v5.pt")
    args = ap.parse_args()
    run = ROOT / "data/experiments" / args.run
    rows = list(csv.DictReader((run / "index.csv").open(encoding="utf-8")))
    events = list(csv.DictReader((run / "events.csv").open(encoding="utf-8")))
    labels = {event["label"]: int(event["step"]) for event in events}
    cs, ce = labels["COVER_START"], labels["COVER_END"]
    pre = [cv2.imread(str(run / rows[i]["file"])) for i in range(max(0, cs - 15), cs)]
    occ = [cv2.imread(str(run / rows[i]["file"])) for i in range(cs, ce)]
    release = [cv2.imread(str(run / rows[i]["file"])) for i in range(ce, min(len(rows), ce + 15))]
    evidence = OnlineEvidence(ROOT / args.gate)
    result = {
        "run": args.run, "cover": [cs, ce],
        "anchor_pose": [float(rows[cs - 1]["pan"]), float(rows[cs - 1]["tilt"])],
        "away_pose": [float(rows[cs]["pan"]), float(rows[cs]["tilt"])],
        "return_pose": [float(rows[-1]["pan"]), float(rows[-1]["tilt"])],
        "release_frames": len(release),
        "verification": evidence.identity(pre, occ, release),
        "identity_field": identity_field(evidence, pre, release),
        "p_visible_median": float(np.median([float(r["p_occluded"]) for r in rows if r["phase"] == "visible"])),
        "p_occluded_median": float(np.median([float(r["p_occluded"]) for r in rows if r["phase"] == "occluded"])),
        "events": events,
    }
    out = ROOT / "data/results/E2.1" / f"relook_{args.run}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
