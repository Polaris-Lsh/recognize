r"""M1 v2：整帧学习遮挡证据，再从检测到的事件定位物体，避免方差峰值错绑袖子。"""
from __future__ import annotations

import json
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from analysis_abc import TRAIN_A, patches
from m1_gate import DATA, DEVICE, GROUPS, OUT, EvidenceGate, infer_interval, train_descriptor


def load_full(run):
    import csv
    directory = DATA / run
    rows = list(csv.DictReader((directory / "index.csv").open(encoding="utf-8")))
    images = [cv2.imread(str(directory / row["file"])) for row in rows]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for image in images]
    color = [image.astype(np.float32) / 255 for image in images]
    small = np.stack([cv2.resize(frame, (64, 48)) for frame in gray])
    small = (small - small.mean((1, 2), keepdims=True)) / (small.std((1, 2), keepdims=True) + 0.05)
    labels = torch.tensor([row["phase"] == "occluded" for row in rows], dtype=torch.long)
    return small, gray, color, labels


def train_gate(runs, seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    model = EvidenceGate().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sequences = []
    for run in runs:
        small, _, _, labels = load_full(run)
        for dx, dy in [(0, 0), (-4, 0), (4, 0), (0, -2), (0, 2)]:
            if dx or dy:
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                augmented = np.stack([cv2.warpAffine(frame, matrix, (64, 48), borderMode=cv2.BORDER_REPLICATE) for frame in small])
            else:
                augmented = small
            sequences.append((torch.tensor(augmented).unsqueeze(1).float(), labels))
    for epoch in range(80):
        random.shuffle(sequences)
        total = 0.0
        for x, y in sequences:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 20 == 0:
            print(f"full gate {runs} epoch={epoch} loss={total / len(sequences):.4f}", flush=True)
    return model.eval()


def event_patches(gray, color, start, end, initial_anchor=False):
    pre_frames = color[:min(15, len(color))] if initial_anchor else (color[max(0, start - 15):start] if start else color[:1])
    pre = np.median(np.stack(pre_frames), axis=0)
    length = max(1, end - start)
    middle = color[start + length // 3:start + 2 * length // 3] or color[start:start + 1]
    occ = np.median(np.stack(middle), axis=0)
    difference = cv2.GaussianBlur(cv2.absdiff(occ, pre).mean(2), (11, 11), 0)
    cy, cx = np.unravel_index(np.argmax(difference), difference.shape)
    patches = [cv2.getRectSubPix(frame, (32, 32), (float(cx), float(cy))) for frame in gray]
    return np.stack(patches), (int(cx), int(cy))


@torch.no_grad()
def event_surprise(model, color, start, end, center, initial_anchor=False, terminal_anchor=False):
    pre_frames = color[:min(15, len(color))] if initial_anchor else (color[max(0, start - 15):start] if start else color[:1])
    release_frames = color[-min(15, len(color)):] if terminal_anchor else (color[end:min(len(color), end + 15)] if end < len(color) else color[-1:])
    pre = np.median(np.stack(pre_frames), axis=0)
    release = np.median(np.stack(release_frames), axis=0)
    before = patches((pre * 255).astype(np.uint8), *center, n=12, jitter=6, seed=99).to(DEVICE)
    after = patches((release * 255).astype(np.uint8), *center, n=12, jitter=6, seed=100).to(DEVICE)
    similarity = float((model(before) * model(after)).sum(1).mean())
    return 1.0 - similarity, similarity


def main():
    folds = {run: (train_gate([r for r in TRAIN_A if r != run]), train_descriptor(run)) for run in TRAIN_A}
    full_gate = train_gate(TRAIN_A)
    full_descriptor = train_descriptor()
    torch.save({"gate": full_gate.state_dict(), "descriptor": full_descriptor.state_dict(),
                "train_runs": TRAIN_A, "inference": "full-frame event; event-difference localization; no phase"}, OUT / "m1_gate_v2.pt")
    result = {"train_runs": TRAIN_A, "inference_uses_phase": False, "runs": {}, "groups": {}}
    segment_ok = 0
    for group, runs in GROUPS.items():
        surprises = []
        for run in runs:
            gate, descriptor = folds.get(run, (full_gate, full_descriptor))
            small, gray, color, labels = load_full(run)
            start, end, _ = infer_interval(gate, small)
            _, center = event_patches(gray, color, start, end)
            value, similarity = event_surprise(descriptor, color, start, end, center)
            truth = np.flatnonzero(labels.numpy())
            truth_start, truth_end = int(truth.min()), int(truth.max() + 1)
            start_error, end_error = start - truth_start, end - truth_end
            passed = abs(start_error) <= 6 and abs(end_error) <= 6
            segment_ok += int(passed)
            surprises.append(value)
            result["runs"][run] = {
                "group": group, "fold_excluded": run in folds, "center": center,
                "detected": [start, end], "truth": [truth_start, truth_end],
                "start_error": start_error, "end_error": end_error, "within_6": passed,
                "surprise": value, "similarity": similarity,
            }
        result["groups"][group] = {"n": len(surprises), "surprise_mean": float(np.mean(surprises)),
                                   "surprise_std": float(np.std(surprises)), "per_run": surprises}
    result["segmentation"] = {"within_6": segment_ok, "total": len(result["runs"]),
                               "passed": segment_ok == len(result["runs"])}
    a, c, b = (result["groups"][group]["surprise_mean"] for group in ("A", "C", "B"))
    result["scoreboard"] = {"A": a, "C": c, "B": b, "B_gt_A": b > a, "B_gt_C": b > c,
                             "A_approx_C": abs(a - c) < 0.15,
                             "passed": b > a and b > c and abs(a - c) < 0.15}
    result["M1_passed"] = result["segmentation"]["passed"] and result["scoreboard"]["passed"]
    (OUT / "m1_gate_v2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"segmentation": result["segmentation"], "groups": result["groups"],
                      "scoreboard": result["scoreboard"], "M1_passed": result["M1_passed"]}, ensure_ascii=False, indent=2))
    for run, values in result["runs"].items():
        if not values["within_6"]:
            print("SEG_FAIL", run, values["detected"], values["truth"], values["start_error"], values["end_error"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["A pen-back", "C control", "B pen-gone"], [a, c, b], color=["#2a9d8f", "#85b7eb", "#e76f51"])
    axes[0].set_ylabel("surprise"); axes[0].set_title(f"M1 v2 scoreboard passed={result['scoreboard']['passed']}")
    errors = [(values["start_error"], values["end_error"]) for values in result["runs"].values()]
    axes[1].scatter([e[0] for e in errors], [e[1] for e in errors], alpha=0.75)
    axes[1].axhline(0, color="gray", lw=0.7); axes[1].axvline(0, color="gray", lw=0.7)
    axes[1].set_xlim(-20, 20); axes[1].set_ylim(-20, 20)
    axes[1].set_xlabel("start error (frames)"); axes[1].set_ylabel("end error (frames)")
    axes[1].set_title(f"full-frame learned gate: {segment_ok}/{len(errors)} within 6")
    fig.tight_layout(); fig.savefig(OUT / "m1_gate_v2_scoreboard.png", dpi=170)


if __name__ == "__main__":
    main()
