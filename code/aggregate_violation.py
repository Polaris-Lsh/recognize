r"""Aggregate reveal-ratio across violation/consistent replicate pairs.

Primary metric (pre-registered): reveal_ratio_z = z deviation first-15 after
uncover / last-15 during occlusion, per run. Pairwise compare.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from stage2 import TemporalWorld, DATA, OUT, DEVICE
from stage2b_experiments import load_run, rollout, dist

CONSISTENT = ["e21b_consistent_002", "e21b_consistent_003", "e21b_consistent_004"]
VIOLATION = ["e21b_violation_001", "e21b_violation_002", "e21b_violation_003"]


def ratio(model, name):
    f, a, ph = load_run(name)
    h, recon, z = rollout(model, f, a)
    ref_h = h[40:70].mean(0); ref_z = z[40:70].mean(0)
    hd = dist(h, ref_h); zd = dist(z, ref_z)
    return {
        "reveal_ratio_h": float(hd[170:185].mean() / hd[155:170].mean()),
        "reveal_ratio_z": float(zd[170:185].mean() / zd[155:170].mean()),
        "reveal_delta_z": float(zd[170:185].mean() - zd[155:170].mean()),
    }


def main():
    model = TemporalWorld().to(DEVICE)
    model.load_state_dict(torch.load(OUT / "temporal_world_v2.pt", map_location=DEVICE))
    model.eval()
    res = {"consistent": {}, "violation": {}}
    for name in CONSISTENT:
        if (DATA / name / "index.csv").exists():
            res["consistent"][name] = ratio(model, name)
    for name in VIOLATION:
        if (DATA / name / "index.csv").exists():
            res["violation"][name] = ratio(model, name)

    def agg(d, key):
        v = [x[key] for x in d.values()]
        return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}

    summary = {}
    for key in ("reveal_ratio_h", "reveal_ratio_z", "reveal_delta_z"):
        c, v = agg(res["consistent"], key), agg(res["violation"], key)
        summary[key] = {
            "consistent": c, "violation": v,
            "effect": v["mean"] - c["mean"],
            "violation_gt_consistent": v["mean"] > c["mean"],
        }
    res["summary"] = summary
    (OUT / "violation_aggregate.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
