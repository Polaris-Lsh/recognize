r"""M1：重现监督学习可见性门控；推理不读取 phase，段界与惊讶分开评分。"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis_abc import Enc, TRAIN_A, prep

DATA = Path("data/experiments")
OUT = Path("data/results/E2.1")
GROUPS = {
    "A": ["A5", "A7", "A9", "A11", "A1", "A2", "A4", "A6", "A8", "A10", "A12", "A13", "A14"],
    "C": ["C1", "C2", "C3", "C4"],
    "B": ["B3", "B4", "B6", "B10", "B11", "B12", "B13", "B14", "B16"],
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PS = 32


class EvidenceGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.temporal = nn.Conv1d(64, 64, 5, padding=2)
        self.head = nn.Conv1d(64, 2, 1)

    def forward(self, x):
        features = self.visual(x)
        h = F.relu(self.temporal(features.t().unsqueeze(0)))
        return self.head(h).squeeze(0).t()


def load_sequence(run):
    directory = DATA / run
    rows = list(csv.DictReader((directory / "index.csv").open(encoding="utf-8")))
    images = [cv2.imread(str(directory / row["file"])) for row in rows]
    gray = np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for image in images])
    variance = cv2.GaussianBlur(gray.var(0), (11, 11), 0)
    cy, cx = np.unravel_index(np.argmax(variance), variance.shape)

    def extract(dx=0, dy=0):
        patches = [cv2.getRectSubPix(frame, (PS, PS), (float(cx + dx), float(cy + dy))) for frame in gray]
        return np.stack(patches)

    raw = extract()
    normalized = (raw - raw.mean((1, 2), keepdims=True)) / (raw.std((1, 2), keepdims=True) + 0.05)
    labels = torch.tensor([row["phase"] == "occluded" for row in rows], dtype=torch.long)
    return raw, normalized, labels, (cx, cy), extract


def train_gate(runs, seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    model = EvidenceGate().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sequences = []
    for run in runs:
        _, _, labels, _, extract = load_sequence(run)
        for dx, dy in [(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)]:
            augmented = extract(dx, dy)
            augmented = (augmented - augmented.mean((1, 2), keepdims=True)) / (augmented.std((1, 2), keepdims=True) + 0.05)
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
            print(f"gate {runs} epoch={epoch} loss={total / len(sequences):.4f}", flush=True)
    return model.eval()


def train_descriptor(exclude=None):
    torch.manual_seed(42)
    model = Enc().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    anchors, positives, negatives = [], [], []
    for k, run in enumerate(TRAIN_A):
        if run == exclude:
            continue
        anchor, positive, negative = prep(run, seed=10 * k)
        anchors.append(anchor); positives.append(positive); negatives.append(negative)
    anchor = torch.cat(anchors).to(DEVICE)
    positive = torch.cat(positives).to(DEVICE)
    negative = torch.cat(negatives).to(DEVICE)
    for _ in range(250):
        za, zb, zn = model(anchor), model(positive), model(negative)
        loss = F.cross_entropy(za @ torch.cat([zb, zn]).T / 0.1, torch.arange(len(za), device=DEVICE))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def infer_interval(model, normalized):
    x = torch.tensor(normalized).unsqueeze(1).float().to(DEVICE)
    logits = model(x)
    gain = F.log_softmax(logits, dim=1)[:, 1] - F.log_softmax(logits, dim=1)[:, 0]
    gain = gain.cpu().numpy()
    prefix = np.concatenate([[0.0], np.cumsum(gain)])
    best = (0, len(gain), float("-inf"))
    for start in range(len(gain)):
        ends = start + 1 + np.argmax(prefix[start + 1:] - prefix[start])
        score = float(prefix[ends] - prefix[start])
        if score > best[2]:
            best = (start, int(ends), score)
    return best[0], best[1], logits.cpu()


@torch.no_grad()
def surprise(model, raw, start, end):
    pre = raw[max(0, start - 5):start] if start else raw[:1]
    release = raw[end:min(len(raw), end + 3)] if end < len(raw) else raw[-1:]
    belief = torch.tensor(pre.mean(0)).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    revealed = torch.tensor(release.mean(0)).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    similarity = float((model(belief) * model(revealed)).sum())
    return 1.0 - similarity, similarity


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = {run: (train_gate([r for r in TRAIN_A if r != run]), train_descriptor(run)) for run in TRAIN_A}
    full_gate = train_gate(TRAIN_A)
    full_descriptor = train_descriptor()
    torch.save({"gate": full_gate.state_dict(), "descriptor": full_descriptor.state_dict(),
                "train_runs": TRAIN_A, "inference": "no phase; max-likelihood single event"}, OUT / "m1_gate.pt")
    result = {"train_runs": TRAIN_A, "inference_uses_phase": False, "runs": {}, "groups": {}}
    segment_ok = 0
    for group, runs in GROUPS.items():
        surprises = []
        for run in runs:
            gate, descriptor = folds.get(run, (full_gate, full_descriptor))
            raw, normalized, labels, center, _ = load_sequence(run)
            start, end, logits = infer_interval(gate, normalized)
            value, similarity = surprise(descriptor, raw, start, end)
            truth = np.flatnonzero(labels.numpy())
            truth_start, truth_end = int(truth.min()), int(truth.max() + 1)
            start_error, end_error = start - truth_start, end - truth_end
            passed = abs(start_error) <= 6 and abs(end_error) <= 6
            segment_ok += int(passed)
            surprises.append(value)
            result["runs"][run] = {
                "group": group, "fold_excluded": run in folds, "center": [int(center[0]), int(center[1])],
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
    (OUT / "m1_gate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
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
    axes[0].set_ylabel("surprise")
    axes[0].set_title(f"M1 scoreboard passed={result['scoreboard']['passed']}")
    errors = [(values["start_error"], values["end_error"]) for values in result["runs"].values()]
    axes[1].scatter([e[0] for e in errors], [e[1] for e in errors], alpha=0.75)
    axes[1].axhline(0, color="gray", lw=0.7); axes[1].axvline(0, color="gray", lw=0.7)
    axes[1].set_xlim(-20, 20); axes[1].set_ylim(-20, 20)
    axes[1].set_xlabel("start error (frames)"); axes[1].set_ylabel("end error (frames)")
    axes[1].set_title(f"learned gate: {segment_ok}/{len(errors)} within 6")
    fig.tight_layout()
    fig.savefig(OUT / "m1_gate_scoreboard.png", dpi=170)


if __name__ == "__main__":
    main()
