r"""因果遮挡门控驱动的真实转头—回看实验；描述子只给证据，不把未见等同于消失。"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from analysis_abc import Enc, patches
from devices.head_client import HeadClient
from experiments.collect_session import wait_for_pose
from m1_gate_causal import EvidenceCausalGate

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class OnlineEvidence:
    def __init__(self, checkpoint: Path):
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        self.gate = EvidenceCausalGate().to(DEVICE)
        self.gate.load_state_dict(saved["gate"])
        self.gate.eval()
        self.descriptor = Enc().to(DEVICE)
        self.descriptor.load_state_dict(saved["descriptor"])
        self.descriptor.eval()
        self.frames = deque(maxlen=5)

    @torch.no_grad()
    def observe(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        small = cv2.resize(gray, (64, 48))
        small = (small - small.mean()) / (small.std() + 0.05)
        self.frames.append(small)
        x = torch.tensor(np.stack(self.frames)).unsqueeze(1).float().to(DEVICE)
        visibility, _ = self.gate(x)
        return float(F.softmax(visibility, dim=1)[-1, 1].cpu())

    @torch.no_grad()
    def identity(self, pre_frames, occ_frames, release_frames):
        pre = np.median(np.stack(pre_frames), axis=0).astype(np.uint8)
        occ = np.median(np.stack(occ_frames), axis=0).astype(np.uint8)
        release = np.median(np.stack(release_frames), axis=0).astype(np.uint8)
        difference = cv2.GaussianBlur(cv2.absdiff(occ, pre).mean(2), (11, 11), 0)
        cy, cx = np.unravel_index(np.argmax(difference), difference.shape)
        before = patches(pre, int(cx), int(cy), n=12, jitter=6, seed=99).to(DEVICE)
        after = patches(release, int(cx), int(cy), n=12, jitter=6, seed=100).to(DEVICE)
        similarity = float((self.descriptor(before) * self.descriptor(after)).sum(1).mean())
        return {"similarity": similarity, "center": [int(cx), int(cy)],
                "evidence": "raw reappearance similarity; absence is not inferred from non-observation"}


class RelookController:
    def __init__(self, mode="relook"):
        self.mode = mode
        self.state = "baseline"
        self.probabilities = deque(maxlen=3)
        self.pre = deque(maxlen=15)
        self.occ = []
        self.release = []
        self.anchor = None
        self.away = None
        self.away_steps = 0

    def observe(self, frame, pose, probability):
        occluded = probability >= 0.5 if len(self.probabilities) < 3 else float(np.median(self.probabilities)) >= 0.5
        self.probabilities.append(probability)
        command = None
        event = None
        if self.state == "baseline":
            self.pre.append(frame)
            if len(self.pre) >= 15:
                self.state = "watch"
                event = "baseline_ready"
            return command, event
        if self.state == "watch":
            self.pre.append(frame)
            if occluded:
                self.anchor = tuple(pose)
                direction = 12 if self.anchor[0] <= 20 else -12
                self.away = (float(np.clip(self.anchor[0] + direction, -40, 40)), self.anchor[1])
                self.state = "occluded"
                self.occ.append(frame)
                command = self.away if self.mode == "relook" else None
                event = "occlusion_detected"
        elif self.state == "occluded":
            self.occ.append(frame)
            self.away_steps += 1
            if self.mode == "relook" and self.away_steps >= 4:
                self.state = "relook"
                command = self.anchor
                event = "lookaway_complete"
        elif self.state == "relook":
            self.release.append(frame)
            if len(self.release) >= 15:
                self.state = "done"
                event = "verification_ready"
        return command, event


def run_replay(run: Path, out: Path, mode: str, gate_path: Path):
    evidence = OnlineEvidence(gate_path)
    controller = RelookController(mode)
    index = run / "index.csv" if (run / "index.csv").exists() else run / "stream.csv"
    rows = list(csv.DictReader(index.open(encoding="utf-8")))
    events = []
    for step, row in enumerate(rows):
        frame = cv2.imread(str(run / row["file"]))
        probability = evidence.observe(frame)
        pose = (float(row["pan"]), float(row["tilt"]))
        command, event = controller.observe(frame, pose, probability)
        if event:
            events.append({"step": step, "event": event, "state": controller.state,
                           "pose": pose, "command": command, "p_occluded": probability})
        if controller.state == "done":
            break
    result = {"run": run.name, "mode": mode, "state": controller.state,
              "anchor": controller.anchor, "away": controller.away, "events": events}
    if controller.state == "done":
        result["verification"] = evidence.identity(list(controller.pre), controller.occ, controller.release)
    truth = [i for i, row in enumerate(rows) if row.get("phase") == "occluded"]
    if truth:
        result["truth_occluded"] = [min(truth), max(truth) + 1]
    out.mkdir(parents=True, exist_ok=False)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_live(args, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    (out / "frames").mkdir()
    evidence = OnlineEvidence(Path(args.gate))
    controller = RelookController(args.mode)
    backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[args.backend]
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("camera failed")
    for _ in range(15):
        cap.read()
    rows = []
    print("Wait for the occlusion prompt. Keep the object visible initially.", flush=True)
    with HeadClient(args.port) as head:
        status = head.read_latest()
        while status is None:
            status = head.read_latest(); time.sleep(0.03)
        current_pose = (status.pan, status.tilt)
        signal_pose = (current_pose[0] + 4 if current_pose[0] <= 36 else current_pose[0] - 4, current_pose[1])
        head.send_pose(*signal_pose)
        wait_for_pose(head, *signal_pose)
        head.send_pose(*current_pose)
        status = wait_for_pose(head, *current_pose)
        current_pose = (status.pan, status.tilt)
        print("Baseline ready: cover after the head finishes its ready wiggle.", flush=True)
        for step in range(args.steps):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"camera read failed at {step}")
            probability = evidence.observe(frame)
            command, event = controller.observe(frame, current_pose, probability)
            if event:
                print(f"{step}: {event} state={controller.state} p={probability:.3f} command={command}", flush=True)
            if command is not None:
                head.send_pose(*command)
                status = wait_for_pose(head, *command)
                time.sleep(args.settle)
                status = head.read_latest() or status
                current_pose = (status.pan, status.tilt)
            name = f"frames/{step:06d}.jpg"
            cv2.imwrite(str(out / name), frame)
            rows.append({"step": step, "pan": current_pose[0], "tilt": current_pose[1],
                         "p_occluded": probability, "state": controller.state,
                         "command_pan": "" if command is None else command[0],
                         "command_tilt": "" if command is None else command[1],
                         "event": event or "", "file": name})
            if controller.state == "done":
                break
    cap.release()
    result = {"mode": args.mode, "condition": args.condition, "state": controller.state,
              "anchor": controller.anchor, "away": controller.away,
              "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if controller.state == "done":
        result["verification"] = evidence.identity(list(controller.pre), controller.occ, controller.release)
    with (out / "stream.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", choices=["relook", "stay"], default="relook")
    ap.add_argument("--replay", default="")
    ap.add_argument("--condition", choices=["A", "B", "C", "unlabeled"], default="unlabeled")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--gate", default=str(ROOT / "data/results/E2.1/m1_gate_causal.pt"))
    args = ap.parse_args()
    out = ROOT / "data/life" / args.run_id
    if args.replay:
        run = Path(args.replay)
        if not run.is_absolute():
            run = ROOT / run
        run_replay(run, out, args.mode, Path(args.gate))
    else:
        run_live(args, out)


if __name__ == "__main__":
    main()
