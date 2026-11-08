r"""Natural experiments on real held-out runs: violation, persistence, self-vs-external.

Runs (all held out from training):
  e21b_consistent_002 : cover -> uncover, pen unchanged
  e21b_violation_001  : cover -> move pen while covered -> uncover (pen elsewhere)
  e21_external_002    : real external motion (pen pushed / person walks)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from stage2 import TemporalWorld, DATA, OUT, DEVICE
from stage2b_experiments import load_run, rollout, dist

MODEL = OUT / "temporal_world_v2.pt"


def load(name):
    f, a, ph = load_run(name)
    rows = list(csv.DictReader((DATA / name / "index.csv").open(encoding="utf-8")))
    return f, a, ph, rows


def phases_slice(phases, name):
    idx = [i for i, p in enumerate(phases) if p == name]
    return (min(idx), max(idx) + 1) if idx else (0, 0)


def run(model):
    out = {}

    # ---- 1. natural violation: same protocol, pen gone vs pen back ----
    viol = {}
    for name in ("e21b_consistent_002", "e21b_violation_001"):
        f, a, ph, rows = load(name)
        h, recon, z = rollout(model, f, a)
        # clean pre-occlusion reference: frames 40-70 (hand appears ~80 in consistent)
        ref_h = h[40:70].mean(0); ref_z = z[40:70].mean(0)
        s, e = phases_slice(ph, "occluded")
        after = np.array([p == "visible" and i >= e for i, p in enumerate(ph)])
        viol[name] = {
            "occl": [s, e],
            "h_after_dev": float(dist(h[after], ref_h).mean()),
            "z_after_dev": float(dist(z[after], ref_z).mean()),
            "h_occl_dev": float(dist(h[s:e], ref_h).mean()),
            "z_occl_dev": float(dist(z[s:e], ref_z).mean()),
        }
    out["violation_natural"] = viol
    # primary metric (pre-registered): reveal reaction ratio, run-internal
    for name in viol:
        f, a, ph, rows = load(name)
        h, recon, z = rollout(model, f, a)
        ref_h = h[40:70].mean(0); ref_z = z[40:70].mean(0)
        hd = dist(h, ref_h); zd = dist(z, ref_z)
        viol[name]["reveal_ratio_h"] = float(hd[170:185].mean() / hd[155:170].mean())
        viol[name]["reveal_ratio_z"] = float(zd[170:185].mean() / zd[155:170].mean())
    out["effect_reveal_ratio_h"] = viol["e21b_violation_001"]["reveal_ratio_h"] - viol["e21b_consistent_002"]["reveal_ratio_h"]
    out["effect_reveal_ratio_z"] = viol["e21b_violation_001"]["reveal_ratio_z"] - viol["e21b_consistent_002"]["reveal_ratio_z"]
    out["violation_effect_h"] = viol["e21b_violation_001"]["h_after_dev"] - viol["e21b_consistent_002"]["h_after_dev"]
    out["violation_effect_z"] = viol["e21b_violation_001"]["z_after_dev"] - viol["e21b_consistent_002"]["z_after_dev"]

    # ---- 2. real occlusion persistence (consistent run) ----
    f, a, ph, rows = load("e21b_consistent_002")
    h, recon, z = rollout(model, f, a)
    ref_h = h[40:70].mean(0); ref_z = z[40:70].mean(0)
    s, e = phases_slice(ph, "occluded")
    before = np.arange(len(ph)) < s
    occl = np.array([p == "occluded" for p in ph])
    after = np.array([p == "visible" and i >= e for i, p in enumerate(ph)])
    def seg(v, ref, m): return float(dist(v[m], ref).mean())
    out["persistence_real"] = {
        "gru": {"before": seg(h, ref_h, before), "occluded": seg(h, ref_h, occl), "after": seg(h, ref_h, after)},
        "z": {"before": seg(z, ref_z, before), "occluded": seg(z, ref_z, occl), "after": seg(z, ref_z, after)},
    }

    # ---- 3. held-out self-vs-external (dyn error) ----
    dyn = {}
    for name in ("e21_external_002", "e21b_consistent_002", "e21b_violation_001"):
        f, a, ph, rows = load(name)
        h, recon, z = rollout(model, f, a)
        err = ((h[:-1] - z[1:]) ** 2).mean(1).numpy()
        by = {}
        for p in sorted(set(ph)):
            m = np.array([x == p for x in ph[:-1]])
            if m.any():
                by[p] = float(err[m].mean())
        dyn[name] = by
    out["dyn_error_heldout"] = dyn
    ext = dyn["e21_external_002"].get("external_motion")
    base = np.mean([v for v in dyn["e21b_consistent_002"].values()] + [v for v in dyn["e21b_violation_001"].values()])
    out["external_spike_heldout"] = ext - base if ext is not None else None
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    args = ap.parse_args()
    model = TemporalWorld().to(DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    model.eval()
    res = run(model)
    outp = OUT / "natural.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
