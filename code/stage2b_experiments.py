r"""Stage2 battery: violation-of-expectation, self-vs-external, structure, timescale.

All analyses use real frames; the violation sequence is spliced from real runs
(continuity is synthetic — labelled as such; natural E2.1b still to be collected).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from stage2 import TemporalWorld, norm, DATA, OUT, DEVICE, SEQ

OUT2 = OUT


def load_run(run_name):
    d = DATA / run_name
    rows = list(csv.DictReader((d / "index.csv").open(encoding="utf-8")))
    frames = torch.stack([norm(cv2.imread(str(d / r["file"]))) for r in rows]).unsqueeze(0).to(DEVICE)
    actions = torch.tensor([[float(r["dpan"]) / 12.0, float(r["dtilt"]) / 12.0] for r in rows],
                           dtype=torch.float32).unsqueeze(0).to(DEVICE)
    phases = [r["phase"] for r in rows]
    return frames, actions, phases


def rollout(model, frames, actions):
    with torch.no_grad():
        hs, recons, zs = model(frames, actions)
    return hs[0].cpu(), recons[0].cpu(), zs[0].cpu()


def dist(v, ref):
    return (1 - F.cosine_similarity(v, ref.unsqueeze(0), dim=1)).numpy()


def splice(model, segments):
    """Roll a list of (frames, actions) segments as ONE continuous rollout."""
    fr = torch.cat([s[0] for s in segments], dim=1)
    ac = torch.cat([s[1] for s in segments], dim=1)
    return rollout(model, fr, ac)


def pose_matched(rows, target_p, target_t, win=20):
    """Return slice whose mean pose best matches (target_p, target_t)."""
    best, best_d = None, 1e9
    for i in range(0, len(rows) - win):
        ps = np.array([[float(r["pan"]), float(r["tilt"])] for r in rows[i:i + win]])
        d = float(((ps.mean(0) - np.array([target_p, target_t])) ** 2).sum())
        if d < best_d:
            best_d, best = d, slice(i, i + win)
    return best


def exp_violation(model):
    """E2.1b synthetic violation: pre(occl) -> occluded(occl) -> reveal variants."""
    of, oa, op = load_run("e21b_consistent_002")
    ef, ea, ep = load_run("e21_external_001")
    # segment slices in frame indices
    orows = list(csv.DictReader((DATA / "e21b_consistent_002" / "index.csv").open(encoding="utf-8")))
    erows = list(csv.DictReader((DATA / "e21_external_001" / "index.csv").open(encoding="utf-8")))
    pre = slice(80, 100)
    occ = slice(100, 130)
    reveal_consistent = slice(175, 195)     # occl run, bottle back
    # pose-match reveal windows to the consistent window to control camera pose
    tp = np.mean([float(r["pan"]) for r in orows[175:195]])
    tt = np.mean([float(r["tilt"]) for r in orows[175:195]])
    reveal_violation = pose_matched(erows[100:220], tp, tt)
    reveal_violation = slice(reveal_violation.start + 100, reveal_violation.stop + 100)  # shift into full-run coords
    reveal_control = pose_matched(erows[:100], tp, tt)  # BEFORE move (bottle present; run-diff control)

    variants = {
        "consistent": [(of[:, pre], oa[:, pre]), (of[:, occ], oa[:, occ]), (of[:, reveal_consistent], oa[:, reveal_consistent])],
        "violation": [(of[:, pre], oa[:, pre]), (of[:, occ], oa[:, occ]), (ef[:, reveal_violation], ea[:, reveal_violation])],
        "control_run_diff": [(of[:, pre], oa[:, pre]), (of[:, occ], oa[:, occ]), (ef[:, reveal_control], ea[:, reveal_control])],
    }
    out = {}
    for name, segs in variants.items():
        h, recon, z = splice(model, segs)
        ref_h = h[:pre.stop - pre.start].mean(0)
        ref_z = z[:pre.stop - pre.start].mean(0)
        rev_start = (pre.stop - pre.start) + (occ.stop - occ.start)
        out[name] = {
            "h_reveal_dev": float(dist(h[rev_start:], ref_h).mean()),
            "z_reveal_dev": float(dist(z[rev_start:], ref_z).mean()),
        }
    out["violation_minus_consistent_h"] = out["violation"]["h_reveal_dev"] - out["consistent"]["h_reveal_dev"]
    out["control_minus_consistent_h"] = out["control_run_diff"]["h_reveal_dev"] - out["consistent"]["h_reveal_dev"]
    out["note"] = "synthetic splice of real frames; natural E2.1b (object moved while covered) still to be collected"
    return out


def exp_self_external(model):
    """E2.2: dyn error ||h_t - z_{t+1}|| — self motion should be predictable via action."""
    res = {}
    for name in ["e21_self_002", "e21_external_001", "e21_handheld_001", "e21b_consistent_002"]:
        frames, actions, phases = load_run(name)
        h, recon, z = rollout(model, frames, actions)
        err = ((h[:-1] - z[1:]) ** 2).mean(1).numpy()
        per_phase = {}
        for ph in sorted(set(phases)):
            m = np.array([p == ph for p in phases[:-1]])
            if m.any():
                per_phase[ph] = float(err[m].mean())
        res[name] = {"mean": float(err.mean()), "by_phase": per_phase}
    ext = res["e21_external_001"]["by_phase"].get("external_motion")
    vis = res["e21_external_001"]["by_phase"].get("visible")
    res["external_spike"] = ext - vis if (ext is not None and vis is not None) else None
    res["self_vs_handheld"] = res["e21_self_002"]["mean"] - res["e21_handheld_001"]["mean"]
    return res


def exp_structure(model):
    """D: does latent organize by condition/phase without labels? (kNN + PCA plot)"""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    feats, labels_z, labels_h = [], [], []
    z_all, h_all, cond_all, phase_all = [], [], [], []
    for name in ["e21_self_002", "e21_external_001", "e21_handheld_001", "e21b_consistent_002"]:
        frames, actions, phases = load_run(name)
        h, recon, z = rollout(model, frames, actions)
        z_all.append(z.numpy()); h_all.append(h.numpy())
        cond_all += [name.split("_")[1]] * z.shape[0]
        phase_all += phases
    z_all = np.concatenate(z_all); h_all = np.concatenate(h_all)
    cond = np.array(cond_all); phase = np.array(phase_all)

    def knn_acc(X, y):
        n = len(y)
        idx = np.random.RandomState(0).permutation(n)
        split = int(0.7 * n)
        clf = KNeighborsClassifier(5).fit(X[idx[:split]], y[idx[:split]])
        return float(clf.score(X[idx[split:]], y[idx[split:]]))

    res = {
        "knn_condition_from_z": knn_acc(z_all, cond),
        "knn_condition_from_h": knn_acc(h_all, cond),
        "knn_phase_from_z": knn_acc(z_all, phase),
        "knn_phase_from_h": knn_acc(h_all, phase),
    }
    # PCA plot colored by condition and phase
    p = PCA(n_components=2).fit_transform(np.vstack([z_all, h_all]))
    pz, ph_ = p[:len(z_all)], p[len(z_all):]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, X, lab, title in [(axes[0], pz, cond, "z (single-frame)"), (axes[1], ph_, phase, "h (GRU state)")]:
        for cl in np.unique(lab):
            m = lab == cl
            ax.scatter(X[m, 0], X[m, 1], s=3, alpha=0.5, label=str(cl))
        ax.set_title(title); ax.legend(fontsize=7, markerscale=3)
    fig.tight_layout(); fig.savefig(OUT2 / "latent_structure.png", dpi=160); plt.close(fig)
    return res


def exp_timescale(model):
    """Memory horizon: autocorr time + deviation vs occlusion duration."""
    frames, actions, phases = load_run("e21_self_002")
    h, recon, z = rollout(model, frames, actions)

    def autocorr_time(v):
        x = v.numpy(); x = x - x.mean(0)
        n = len(x)
        denom = (x ** 2).sum(0)
        for lag in range(1, n):
            c = float(((x[:-lag] * x[lag:]).sum(0) / (denom + 1e-8)).mean())
            if c < 0.5:
                return lag
        return n

    # deviation vs occlusion length (synthetic: use occlusion run windows)
    of, oa, op = load_run("e21b_consistent_002")
    h, recon, z = rollout(model, of, oa)
    ref_h = h[:100].mean(0); ref_z = z[:100].mean(0)
    lengths = {}
    for L in (5, 10, 20, 40, 70):
        m = np.zeros(len(op), bool); m[100:100 + L] = True
        lengths[L] = {
            "gru_dev": float(dist(h[m], ref_h).mean()),
            "z_dev": float(dist(z[m], ref_z).mean()),
        }
    return {
        "autocorr_time_h": autocorr_time(rollout(model, *load_run("e21_self_002")[:2])[0]),
        "autocorr_time_z": autocorr_time(rollout(model, *load_run("e21_self_002")[:2])[2]),
        "dev_vs_occl_len": lengths,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "temporal_world.pt"))
    ap.add_argument("--out", default=str(OUT2 / "battery.json"))
    args = ap.parse_args()
    model = TemporalWorld().to(DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()
    battery = {
        "violation_E21b_synthetic": exp_violation(model),
        "self_vs_external_E22": exp_self_external(model),
        "structure_D": exp_structure(model),
        "timescale": exp_timescale(model),
    }
    Path(args.out).write_text(json.dumps(battery, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(battery, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
