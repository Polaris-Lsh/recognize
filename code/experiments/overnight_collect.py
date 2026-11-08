"""Safe overnight collector: repeated fixed-length sessions with cooldowns.

Example:
  .venv\\Scripts\\python.exe -m experiments.overnight_collect \
      --hours 3 --chunk-steps 300 --strategy coverage --scene desk_a \
      --port COM4 --camera 1 --backend dshow

This does NOT train or change hypotheses. It only collects chunks and stops
on repeated failures, low disk, or time limit.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--chunk-steps", type=int, default=300)
    parser.add_argument("--strategy", choices=["random", "coverage", "grid"], default="random")
    parser.add_argument("--scene", default="desk_a")
    parser.add_argument("--place", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--backend", choices=["dshow", "msmf", "any"], default="msmf")
    parser.add_argument("--settle", type=float, default=0.6)
    parser.add_argument("--max-step", type=float, default=12.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--cooldown", type=float, default=45.0)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data" / "experiments"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"overnight_{time.strftime('%Y%m%d_%H%M%S')}.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    deadline = time.monotonic() + args.hours * 3600
    chunk = 0
    failures = 0

    log(f"start hours={args.hours} strategy={args.strategy} chunk={args.chunk_steps}")
    while time.monotonic() < deadline:
        if args.max_chunks and chunk >= args.max_chunks:
            log("max chunks reached")
            break
        if free_gb(out) < args.min_free_gb:
            log(f"disk low: {free_gb(out):.1f} GB; stop")
            break

        run_id = f"train_{args.strategy}_{time.strftime('%Y%m%d_%H%M%S')}_{chunk:03d}"
        cmd = [
            sys.executable, "-B", "-m", "experiments.collect_session",
            "--port", args.port,
            "--camera", str(args.camera),
            "--backend", args.backend,
            "--steps", str(args.chunk_steps),
            "--split", "train",
            "--strategy", args.strategy,
            "--run-id", run_id,
            "--scene", args.scene,
            "--place", args.place,
            "--note", args.note,
            "--max-step", str(args.max_step),
            "--settle", str(args.settle),
            "--width", str(args.width),
            "--height", str(args.height),
            "--out", str(out),
        ]
        log("run " + " ".join(cmd))
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            failures += 1
            log(f"chunk failed rc={proc.returncode} failures={failures}")
            if failures >= 3:
                log("3 consecutive failures; stop")
                break
            time.sleep(10)
            continue

        failures = 0
        chunk += 1
        log(f"chunk {chunk} done; free={free_gb(out):.1f} GB")
        time.sleep(args.cooldown)

    log(f"stop after {chunk} chunks; log={log_path}")


if __name__ == "__main__":
    main()
