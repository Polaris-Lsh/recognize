r"""静态真实数据回放头：执行主动动作，独立夜间段冻结评分。"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from evaluate_life import evaluate_model, load_probe
from life import learning_progress, pose_bin
from models.online_world import OnlineWorld, preprocess

ROOT = Path(__file__).resolve().parents[1]


class ReplayHead:
    def __init__(self, runs):
        self.records = []
        for run in runs:
            if not (run / "index.csv").exists():
                continue
            rows = list(csv.DictReader((run / "index.csv").open(encoding="utf-8")))
            self.records.extend((float(row["pan"]), float(row["tilt"]), run / row["file"]) for row in rows)
        self.poses = np.array([[record[0], record[1]] for record in self.records], dtype=np.float32)
        self.current = self.poses[0].copy()

    def reset(self, index):
        self.current = self.poses[index].copy()
        return self._observe()

    def _observe(self):
        distances = ((self.poses - self.current) ** 2).sum(1)
        pan, tilt, path = self.records[int(np.argmin(distances))]
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"cannot read {path}")
        self.current = np.array([pan, tilt], dtype=np.float32)
        return preprocess(frame), self.current.copy(), str(path.relative_to(ROOT))

    def step(self, target):
        self.current = np.array(target, dtype=np.float32)
        self.current[0] = np.clip(self.current[0], -40, 40)
        self.current[1] = np.clip(self.current[1], -20, 20)
        return self._observe()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", choices=["curiosity", "coverage", "progress", "random"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--probe-every", type=int, default=50)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads((ROOT / "data/results/T6/splits.json").read_text(encoding="utf-8"))
    train_runs = [ROOT / "data/experiments" / name for name in splits["train"] if name.startswith("train_random_")]
    probe_run = ROOT / "data/experiments" / splits["test_same"][0]
    environment = ReplayHead(train_runs)
    probe = load_probe(probe_run)
    world = OnlineWorld(device, args.seed)
    name = f"sim_{args.drive}_{args.seed}"
    out = ROOT / "data/life" / name
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({"environment_runs": len(train_runs), "environment_frames": len(environment.records),
                   "probe": str(probe_run.relative_to(ROOT)), "retrieval": "nearest recorded pose",
                   "scene": "wardrobe_night_static"})
    (out / "protocol.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    previous_x, pose, filename = environment.reset(rng.randrange(len(environment.records)))
    probe_history = []
    error_history = {}
    pose_counts = {pose_bin(*pose): 1}

    def checkpoint(step):
        payload = world.state()
        payload.update({"config": config, "policy_rng": rng.getstate(),
                        "error_history": error_history, "pose_counts": pose_counts})
        torch.save(payload, out / "model.pt")
        metrics = evaluate_model(world.model, probe, device)
        probe_history.append({"step": step, "seen": world.seen, "metrics": metrics})
        (out / "probe_history.json").write_text(json.dumps(probe_history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name} step={step} true={metrics['true']:.6f} zero={metrics['zero']:.6f} "
              f"shuffled={metrics['shuffled']:.6f}", flush=True)

    checkpoint(0)
    fields = ["step", "pan", "tilt", "action_dpan", "action_dtilt", "uncertainty",
              "prediction_mse", "zero_action_mse", "random_action_mse", "copy_mse", "trained_on", "file"]
    with (out / "stream.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for step in range(1, args.steps + 1):
            candidates = [(0.0, 0.0)] + [(rng.uniform(-6, 6), rng.uniform(-6, 6)) for _ in range(12)]
            targets = [np.clip([pose[0] + p, pose[1] + t], [-40, -20], [40, 20]) for p, t in candidates]
            requested = [(float(target[0] - pose[0]), float(target[1] - pose[1])) for target in targets]
            uncertainty = ""
            if args.drive == "curiosity" and step > 8 and len(world.buffer) >= 4:
                choice, scores = world.choose(previous_x, requested)
                uncertainty = f"{scores[choice]:.8f}"
            elif args.drive == "coverage" and step > 8:
                counts = [pose_counts.get(pose_bin(*target), 0) for target in targets]
                best = min(counts)
                choice = rng.choice([i for i, count in enumerate(counts) if count == best])
            elif args.drive == "progress" and step > 8:
                scores = [learning_progress(pose_bin(*target), error_history, pose_counts) for target in targets]
                best = max(scores)
                choice = rng.choice([i for i, score in enumerate(scores) if score == best])
            else:
                choice = rng.randrange(len(candidates))
            old_pose = pose.copy()
            x, pose, filename = environment.step(targets[choice])
            action = torch.tensor(pose - old_pose, dtype=torch.float32)
            prediction, _ = world.predict(previous_x, action)
            zero, _ = world.predict(previous_x, torch.zeros(2))
            random_action = torch.tensor([rng.uniform(-6, 6), rng.uniform(-6, 6)], dtype=torch.float32)
            alternative, _ = world.predict(previous_x, random_action)
            y = x.to(device)
            values = [F.mse_loss(prediction, y).item(), F.mse_loss(zero, y).item(),
                      F.mse_loss(alternative, y).item(), F.mse_loss(previous_x.to(device), y).item()]
            key = pose_bin(*pose)
            pose_counts[key] = pose_counts.get(key, 0) + 1
            error_history.setdefault(key, []).append(values[0])
            trained_on = int(step % 5 != 0)
            if trained_on:
                world.remember(previous_x, action, x)
            world.learn()
            writer.writerow({"step": step, "pan": f"{pose[0]:.3f}", "tilt": f"{pose[1]:.3f}",
                             "action_dpan": f"{action[0]:.3f}", "action_dtilt": f"{action[1]:.3f}",
                             "uncertainty": uncertainty, "prediction_mse": f"{values[0]:.6f}",
                             "zero_action_mse": f"{values[1]:.6f}", "random_action_mse": f"{values[2]:.6f}",
                             "copy_mse": f"{values[3]:.6f}", "trained_on": trained_on, "file": filename})
            stream.flush()
            previous_x = x
            if step % args.probe_every == 0:
                checkpoint(step)
    if probe_history[-1]["step"] != args.steps:
        checkpoint(args.steps)
    (out / "summary.json").write_text(json.dumps({"initial": probe_history[0], "final": probe_history[-1]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
