r"""Causal v5：加入多视角可见负样本，修复新视角被全判遮挡的域偏移。"""
from __future__ import annotations

import csv
import json
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from analysis_abc import TRAIN_A
from m1_gate import DATA, DEVICE, GROUPS, OUT, train_descriptor
from m1_gate_causal import EvidenceCausalGate
from m1_gate_v2 import event_patches, event_surprise, load_full
from m1_gate_v3 import infer_interval

VISIBLE_RUNS = ["e21_self_002", "probe_world_static_002"]


def load_visible(run):
    directory = DATA / run
    rows = list(csv.DictReader((directory / "index.csv").open(encoding="utf-8")))
    small = []
    for row in rows:
        image = cv2.imread(str(directory / row["file"]))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        small.append(cv2.resize(gray, (64, 48)))
    small = np.stack(small)
    small = (small - small.mean((1, 2), keepdims=True)) / (small.std((1, 2), keepdims=True) + 0.05)
    return small, torch.zeros(len(small), dtype=torch.long)


def train_gate(runs, seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    model = EvidenceCausalGate().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sequences = []
    for run in runs:
        small, _, _, labels = load_full(run)
        occ = np.flatnonzero(labels.numpy())
        start, end = int(occ.min()), int(occ.max())
        for dx, dy in [(0, 0), (-4, 0), (4, 0), (0, -2), (0, 2)]:
            if dx or dy:
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                augmented = np.stack([cv2.warpAffine(frame, matrix, (64, 48), borderMode=cv2.BORDER_REPLICATE) for frame in small])
            else:
                augmented = small
            sequences.append((torch.tensor(augmented).unsqueeze(1).float(), labels, start, end))
    for run in VISIBLE_RUNS:
        small, labels = load_visible(run)
        for dx, dy in [(0, 0), (-4, 0), (4, 0), (0, -2), (0, 2)]:
            if dx or dy:
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                augmented = np.stack([cv2.warpAffine(frame, matrix, (64, 48), borderMode=cv2.BORDER_REPLICATE) for frame in small])
            else:
                augmented = small
            sequences.append((torch.tensor(augmented).unsqueeze(1).float(), labels, None, None))
    for epoch in range(80):
        random.shuffle(sequences)
        total = 0.0
        for x, y, start, end in sequences:
            x, y = x.to(DEVICE), y.to(DEVICE)
            visibility, boundaries = model(x)
            loss = F.cross_entropy(visibility, y)
            if start is not None:
                loss = loss + F.cross_entropy(boundaries[:, 0].unsqueeze(0), torch.tensor([start], device=DEVICE))
                loss = loss + F.cross_entropy(boundaries[:, 1].unsqueeze(0), torch.tensor([end], device=DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 20 == 0:
            print(f"causal v5 {runs} epoch={epoch} loss={total / len(sequences):.4f}", flush=True)
    return model.eval()


def main():
    folds = {run: (train_gate([r for r in TRAIN_A if r != run]), train_descriptor(run)) for run in TRAIN_A}
    full_gate = train_gate(TRAIN_A)
    full_descriptor = train_descriptor()
    torch.save({"gate": full_gate.state_dict(), "descriptor": full_descriptor.state_dict(),
                "train_runs": TRAIN_A, "visible_runs": VISIBLE_RUNS,
                "causal_per_frame": True, "terminal_anchor": False}, OUT / "m1_gate_causal_v5.pt")
    result = {"train_runs": TRAIN_A, "visible_runs": VISIBLE_RUNS, "inference_uses_phase": False,
              "causal_per_frame": True, "terminal_anchor": False, "runs": {}, "groups": {}}
    segment_ok = 0
    for group, runs in GROUPS.items():
        surprises = []
        for run in runs:
            gate, descriptor = folds.get(run, (full_gate, full_descriptor))
            small, gray, color, labels = load_full(run)
            start, end = infer_interval(gate, small)
            _, center = event_patches(gray, color, start, end, initial_anchor=True)
            value, similarity = event_surprise(descriptor, color, start, end, center,
                                               initial_anchor=True, terminal_anchor=False)
            truth = np.flatnonzero(labels.numpy())
            truth_start, truth_end = int(truth.min()), int(truth.max() + 1)
            start_error, end_error = start - truth_start, end - truth_end
            passed = abs(start_error) <= 6 and abs(end_error) <= 6
            segment_ok += int(passed)
            surprises.append(value)
            result["runs"][run] = {"group": group, "fold_excluded": run in folds, "center": center,
                                   "detected": [start, end], "truth": [truth_start, truth_end],
                                   "start_error": start_error, "end_error": end_error,
                                   "within_6": passed, "surprise": value, "similarity": similarity}
        result["groups"][group] = {"n": len(surprises), "surprise_mean": float(np.mean(surprises)),
                                   "surprise_std": float(np.std(surprises)), "per_run": surprises}
    result["segmentation"] = {"within_6": segment_ok, "total": len(result["runs"]),
                               "passed": segment_ok == len(result["runs"])}
    a, c, b = (result["groups"][group]["surprise_mean"] for group in ("A", "C", "B"))
    result["scoreboard"] = {"A": a, "C": c, "B": b, "B_gt_A": b > a, "B_gt_C": b > c,
                             "A_approx_C": abs(a - c) < 0.15,
                             "passed": b > a and b > c and abs(a - c) < 0.15}
    result["M1_passed"] = result["segmentation"]["passed"] and result["scoreboard"]["passed"]
    (OUT / "m1_gate_causal_v5.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"segmentation": result["segmentation"], "groups": result["groups"],
                      "scoreboard": result["scoreboard"], "M1_passed": result["M1_passed"]}, ensure_ascii=False, indent=2))
    for run, values in result["runs"].items():
        if not values["within_6"]:
            print("SEG_FAIL", run, values["detected"], values["truth"], values["start_error"], values["end_error"])


if __name__ == "__main__":
    main()
