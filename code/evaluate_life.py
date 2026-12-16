r"""在公共真实转移上比较 life 模型，评估期间不更新参数。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from models.online_world import OnlineWorld, preprocess

ROOT = Path(__file__).resolve().parents[1]


def load_probe(run: Path, start: int = 0, stop: int | None = None) -> dict:
    rows = list(csv.DictReader((run / "index.csv").open(encoding="utf-8")))[start:stop]
    frames = [cv2.imread(str(run / row["file"])) for row in rows]
    if any(frame is None for frame in frames):
        raise RuntimeError("probe contains unreadable frames")
    actions = torch.tensor([[float(row["dpan"]), float(row["dtilt"])] for row in rows[1:]])
    return {
        "x": torch.stack([preprocess(frame) for frame in frames[:-1]]),
        "y": torch.stack([preprocess(frame) for frame in frames[1:]]),
        "actions": actions,
        "shuffled": actions[torch.randperm(len(actions), generator=torch.Generator().manual_seed(42))],
    }


@torch.no_grad()
def evaluate_model(model, probe: dict, device: str, per_transition: bool = False) -> dict:
    model.eval()
    errors = {key: [] for key in ["true", "zero", "shuffled", "copy", "disagreement"]}
    for start in range(0, len(probe["actions"]), 16):
        xb = probe["x"][start:start + 16].to(device)
        yb = probe["y"][start:start + 16].to(device)
        ab = probe["actions"][start:start + 16].to(device)
        sb = probe["shuffled"][start:start + 16].to(device)
        z = model.encode(xb)

        def predict(action):
            latent = model.next_latents(z, action)
            images = [model.decode_next(zn, xb) for zn in latent]
            return images, (images[0] + images[1]) / 2

        true_images, true_prediction = predict(ab)
        _, zero_prediction = predict(torch.zeros_like(ab))
        _, shuffled_prediction = predict(sb)
        errors["true"].extend(true_prediction.sub(yb).square().mean((1, 2, 3)).cpu().tolist())
        errors["zero"].extend(zero_prediction.sub(yb).square().mean((1, 2, 3)).cpu().tolist())
        errors["shuffled"].extend(shuffled_prediction.sub(yb).square().mean((1, 2, 3)).cpu().tolist())
        errors["copy"].extend(xb.sub(yb).square().mean((1, 2, 3)).cpu().tolist())
        errors["disagreement"].extend(true_images[0].sub(true_images[1]).square().mean((1, 2, 3)).cpu().tolist())
    metrics = {key: float(np.mean(value)) for key, value in errors.items()}
    metrics["true_wins_zero"] = float(np.mean(np.array(errors["true"]) < np.array(errors["zero"])))
    metrics["true_wins_shuffled"] = float(np.mean(np.array(errors["true"]) < np.array(errors["shuffled"])))
    if per_transition:
        metrics["per_transition"] = errors
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="data/results/LifeV1/comparison.json")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    probe = load_probe(run, args.start, args.stop)
    result = {"probe": args.run, "start": args.start, "stop": args.stop,
              "transitions": len(probe["actions"]), "models": {}}

    for name in args.models:
        checkpoint = Path(name)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / "data" / "life" / name / "model.pt"
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        world = OnlineWorld(device, residual=saved.get("config", {}).get("residual", False))
        world.model.load_state_dict(saved["model"])
        metrics = evaluate_model(world.model, probe, device, per_transition=True)
        result["models"][name] = metrics
        print(name, json.dumps({key: value for key, value in metrics.items() if key != "per_transition"}))

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
