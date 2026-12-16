r"""Claire life v1：在线动作世界模型，以预测头分歧主动选择下一次观察。"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from devices.head_client import HeadClient
from experiments.collect_session import wait_for_pose
from evaluate_life import evaluate_model, load_probe
from models.online_world import OnlineWorld, preprocess, to_image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "life"
FIELDS = [
    "step", "wall_time", "pan", "tilt", "requested_dpan", "requested_dtilt",
    "action_dpan", "action_dtilt", "drive", "policy_uncertainty", "prediction_mse",
    "zero_action_mse", "random_action_mse", "copy_mse", "disagreement", "loss",
    "trained_on", "file",
]


def mean_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    keys = ["prediction_mse", "zero_action_mse", "random_action_mse", "copy_mse", "disagreement"]
    out = {"n": len(rows)}
    for key in keys:
        out[key] = float(np.mean([float(row[key]) for row in rows]))
    out["zero_minus_prediction"] = out["zero_action_mse"] - out["prediction_mse"]
    out["random_minus_prediction"] = out["random_action_mse"] - out["prediction_mse"]
    return out


def pose_bin(pan: float, tilt: float) -> tuple[int, int]:
    return int(np.floor(pan / 5)), int(np.floor(tilt / 5))


def learning_progress(key, history, counts) -> tuple[float, int]:
    values = history.get(key, [])
    if len(values) < 2:
        progress = 0.0
    else:
        middle = len(values) // 2
        progress = float(np.mean(values[:middle]) - np.mean(values[middle:]))
    return progress, -counts.get(key, 0)


def initial_row(frame_name: str, pan: float, tilt: float, drive: str) -> dict:
    row = {key: "" for key in FIELDS}
    row.update({"step": 0, "wall_time": datetime.now().astimezone().isoformat(timespec="seconds"),
                "pan": f"{pan:.3f}", "tilt": f"{tilt:.3f}", "drive": drive,
                "trained_on": 0, "file": frame_name})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=f"life_{int(time.time())}")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--drive", choices=["curiosity", "random", "coverage", "progress"], default="coverage")
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--max-step", type=float, default=6.0)
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--holdout-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--residual", action="store_true", help="predict action-induced change instead of full next image")
    ap.add_argument("--resume", default="", help="checkpoint with model and, when present, optimizer and replay")
    ap.add_argument("--probe", default="", help="frozen run evaluated during training, never added to replay")
    ap.add_argument("--probe-every", type=int, default=50)
    ap.add_argument("--replay", default="", help="existing experiment run directory; executes recorded actions")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = ROOT / resume_path
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        args.residual = checkpoint.get("config", {}).get("residual", args.residual)
    world = OnlineWorld(device, args.seed, batch_size=args.batch_size, updates=args.updates, residual=args.residual)
    error_history = {}
    pose_counts = {}
    if checkpoint is not None:
        world.restore(checkpoint)
        error_history = checkpoint.get("error_history", {})
        pose_counts = checkpoint.get("pose_counts", {})
        if "policy_rng" in checkpoint:
            rng.setstate(checkpoint["policy_rng"])
        print(f"resumed {resume_path}: seen={world.seen} replay={len(world.buffer)}", flush=True)
    out = DATA / args.run_id
    (out / "frames").mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "device": device, "model": "two-head action-conditioned predictive autoencoder",
                   "intrinsic_signal": "pre-action ensemble disagreement; no external reward",
                   "causal_alignment": "row t action is measured displacement from obs t-1 to obs t",
                   "normalization": "RGB [-1,1], action degrees / 12 in model"})
    (out / "protocol.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    probe = None
    if args.probe:
        probe_path = Path(args.probe)
        if not probe_path.is_absolute():
            probe_path = ROOT / probe_path
        probe = load_probe(probe_path)
    probe_history = []

    def save_checkpoint(name: str) -> None:
        payload = world.state()
        payload.update({"config": config, "policy_rng": rng.getstate(),
                        "error_history": error_history, "pose_counts": pose_counts})
        torch.save(payload, out / name)

    def probe_checkpoint(step: int) -> None:
        relative = f"checkpoints/step_{step:06d}.pt"
        (out / "checkpoints").mkdir(exist_ok=True)
        save_checkpoint(relative)
        if probe is not None:
            metrics = evaluate_model(world.model, probe, device)
            probe_history.append({"session_step": step, "seen": world.seen,
                                  "checkpoint": relative, "metrics": metrics})
            (out / "probe_history.json").write_text(json.dumps(probe_history, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"probe step={step} seen={world.seen} true={metrics['true']:.6f} "
                  f"zero={metrics['zero']:.6f} shuffled={metrics['shuffled']:.6f}", flush=True)

    if probe is not None:
        probe_checkpoint(0)

    cap = None
    rows: list[dict] = []

    def transition(writer, step: int, previous_x: torch.Tensor, frame: np.ndarray,
                   action: tuple[float, float], requested: tuple[float, float],
                   pan: float, tilt: float, drive: str, uncertainty: float | str,
                   frame_name: str) -> torch.Tensor:
        x = preprocess(frame)
        a = torch.tensor(action, dtype=torch.float32)
        control = torch.tensor([rng.uniform(-args.max_step, args.max_step),
                                rng.uniform(-args.max_step, args.max_step)], dtype=torch.float32)
        prediction, disagreement = world.predict(previous_x, a)
        zero_prediction, _ = world.predict(previous_x, torch.zeros(2))
        random_prediction, _ = world.predict(previous_x, control)
        y = x.to(device)
        metrics = {
            "prediction_mse": F.mse_loss(prediction, y).item(),
            "zero_action_mse": F.mse_loss(zero_prediction, y).item(),
            "random_action_mse": F.mse_loss(random_prediction, y).item(),
            "copy_mse": F.mse_loss(previous_x.to(device), y).item(),
        }
        error_history.setdefault(pose_bin(pan, tilt), []).append(metrics["prediction_mse"])
        trained_on = int(args.holdout_every == 0 or step % args.holdout_every != 0)
        if trained_on:
            world.remember(previous_x, a, x)
        loss = world.learn()
        row = {
            "step": step, "wall_time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "pan": f"{pan:.3f}", "tilt": f"{tilt:.3f}",
            "requested_dpan": f"{requested[0]:.3f}", "requested_dtilt": f"{requested[1]:.3f}",
            "action_dpan": f"{action[0]:.3f}", "action_dtilt": f"{action[1]:.3f}",
            "drive": drive, "policy_uncertainty": uncertainty,
            **{key: f"{value:.6f}" for key, value in metrics.items()},
            "disagreement": f"{disagreement:.6f}", "loss": f"{loss:.6f}",
            "trained_on": trained_on, "file": frame_name,
        }
        writer.writerow(row)
        rows.append(row)
        actual_image = to_image(x)
        predicted_image = to_image(prediction)
        error_image = np.clip(np.abs(actual_image.astype(np.float32) - predicted_image) * 3, 0, 255).astype(np.uint8)
        panel = cv2.resize(np.hstack([actual_image, predicted_image, error_image]), (768, 256), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / "latest.jpg"), panel)
        print(f"{step}/{args.steps} action=({action[0]:+.1f},{action[1]:+.1f}) "
              f"pred={metrics['prediction_mse']:.4f} zero={metrics['zero_action_mse']:.4f} "
              f"loss={loss:.4f} holdout={1 - trained_on}", flush=True)
        if probe is not None and args.probe_every > 0 and step % args.probe_every == 0:
            probe_checkpoint(step)
        return x

    with (out / "stream.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()

        if args.replay:
            run = Path(args.replay)
            if not run.is_absolute():
                run = ROOT / run
            recorded = list(csv.DictReader((run / "index.csv").open(encoding="utf-8")))
            limit = min(args.steps + 1, len(recorded))
            first = cv2.imread(str(run / recorded[0]["file"]))
            if first is None:
                raise RuntimeError("cannot read replay initial frame")
            cv2.imwrite(str(out / "frames/000000.jpg"), first)
            previous_x = preprocess(first)
            row0 = initial_row("frames/000000.jpg", float(recorded[0]["pan"]), float(recorded[0]["tilt"]), "replay")
            writer.writerow(row0)
            for step in range(1, limit):
                record = recorded[step]
                frame = cv2.imread(str(run / record["file"]))
                if frame is None:
                    raise RuntimeError(f"cannot read replay frame {record['file']}")
                name = f"frames/{step:06d}.jpg"
                cv2.imwrite(str(out / name), frame)
                action = (float(record["dpan"]), float(record["dtilt"]))
                previous_x = transition(writer, step, previous_x, frame, action, action,
                                        float(record["pan"]), float(record["tilt"]), "replay", "", name)
            stream.flush()
        else:
            backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend]
            cap = cv2.VideoCapture(args.camera, backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise SystemExit("camera failed")
            for _ in range(15):
                cap.read()
            with HeadClient(args.port) as head:
                deadline = time.monotonic() + 3
                status = None
                while status is None and time.monotonic() < deadline:
                    status = head.read_latest()
                    time.sleep(0.03)
                if status is None:
                    raise RuntimeError("no status from head")
                current_pan, current_tilt = status.pan, status.tilt
                initial_key = pose_bin(current_pan, current_tilt)
                pose_counts[initial_key] = pose_counts.get(initial_key, 0) + 1
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("camera read failed at initial frame")
                cv2.imwrite(str(out / "frames/000000.jpg"), frame)
                previous_x = preprocess(frame)
                writer.writerow(initial_row("frames/000000.jpg", current_pan, current_tilt, args.drive))
                stream.flush()

                for step in range(1, args.steps + 1):
                    candidates = [(0.0, 0.0)] + [
                        (rng.uniform(-args.max_step, args.max_step),
                         rng.uniform(-args.max_step, args.max_step))
                        for _ in range(args.candidates)
                    ]
                    targets = [(float(np.clip(current_pan + p, -40, 40)),
                                float(np.clip(current_tilt + t, -20, 30))) for p, t in candidates]
                    requested = [(target[0] - current_pan, target[1] - current_tilt) for target in targets]
                    uncertainty: float | str = ""
                    if args.drive == "curiosity" and step > args.warmup and len(world.buffer) >= 4:
                        choice, scores = world.choose(previous_x, requested)
                        uncertainty = f"{scores[choice]:.6f}"
                    elif args.drive == "coverage" and step > args.warmup:
                        counts = [pose_counts.get(pose_bin(*target), 0) for target in targets]
                        best_count = min(counts)
                        choice = rng.choice([i for i, count in enumerate(counts) if count == best_count])
                    elif args.drive == "progress" and step > args.warmup:
                        scores = [learning_progress(pose_bin(*target), error_history, pose_counts) for target in targets]
                        best_score = max(scores)
                        choice = rng.choice([i for i, score in enumerate(scores) if score == best_score])
                    else:
                        choice = rng.randrange(len(requested))
                    target = targets[choice]
                    before_pan, before_tilt = current_pan, current_tilt
                    head.send_pose(*target)
                    status = wait_for_pose(head, *target)
                    time.sleep(args.settle)
                    status = head.read_latest() or status
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"camera read failed at step {step}")
                    current_pan, current_tilt = status.pan, status.tilt
                    key = pose_bin(current_pan, current_tilt)
                    pose_counts[key] = pose_counts.get(key, 0) + 1
                    action = (current_pan - before_pan, current_tilt - before_tilt)
                    name = f"frames/{step:06d}.jpg"
                    cv2.imwrite(str(out / name), frame)
                    previous_x = transition(writer, step, previous_x, frame, action, requested[choice],
                                            current_pan, current_tilt, args.drive, uncertainty, name)
                    stream.flush()
            cap.release()
            cap = None

    if cap is not None:
        cap.release()
    save_checkpoint("model.pt")
    observed = [row for row in rows if row["step"] > 0]
    if probe is not None and (not probe_history or probe_history[-1]["session_step"] != len(observed)):
        probe_checkpoint(len(observed))
    midpoint = len(observed) // 2
    summary = {
        "run_id": args.run_id,
        "mode": "replay" if args.replay else "live",
        "drive": "replay" if args.replay else args.drive,
        "steps": len(observed),
        "train": mean_metrics([row for row in observed if row["trained_on"] == 1]),
        "holdout": mean_metrics([row for row in observed if row["trained_on"] == 0]),
        "early": mean_metrics(observed[:midpoint]),
        "late": mean_metrics(observed[midpoint:]),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[LIFE] saved {out}")


if __name__ == "__main__":
    main()
