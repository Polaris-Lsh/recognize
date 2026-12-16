# Claire — Growing visual understanding from its own gaze

[中文](README.zh-CN.md) · [Value ledger / 结论总账](docs/20-价值总账.md)

> A minimal embodied-vision experiment: a two-axis camera head that learns only from its own actions and raw pixels — no labels, no pretrained vision models.
> Research sprint: 2026-11-07 → 11-10 (three days), archived afterwards as a prototype.

**Question.** Without labels, only by turning its head and looking, can a blank visual system grow a little understanding of the world?

**Core finding — knowing ≠ expecting.**
The system can encode *what happened* (pen came back vs. pen is gone: 0.79 leave-one-run-out decodable from its recurrent state), yet it is not *surprised* when the pen disappears (reveal response 1.024 vs 1.575, 3 pairs, null). Prediction is not expectation. Stability stops at "scene inertia", not object permanence.

The full strict distillation — every claim with file-level evidence, limits, dead ends, reusable assets and next steps — is **[docs/20-价值总账.md](docs/20-价值总账.md)** (Chinese).

## Findings that survived re-checking

| # | Finding | Key numbers | Limit |
|---|---|---|---|
| 1 | Action-conditioned prediction (A) holds **only where actions are measured properly** | T6 test_same (1185 pairs): True .0216 < Zero .0651 < Shuffle .0897 < Copy .1822; wardrobe corr(action, frame diff) .747; desk −.144, bed −.016 → measurement failure | single scene, single seed, pixel MSE |
| 2 | An **object-identity descriptor emerges for free** from disappearance ↔ reappearance (zero labels, iSEE/Gibson principle) | held-out pen back **.754** vs violation mean **−.239** (4/4 separated) | small n; see caveat below |
| 3 | State encodes event outcome, **but does not expect** | LORO h .79 vs single-frame z .50 vs pose .27; reveal response violation 1.024 vs consistent 1.575 (−.55, 3 pairs) | clean negative result |
| 4 | Persistence across 70-frame occlusion: **scene inertia, not object permanence** | GRU .00127 < EMA(0.5) .00251 (≈2× closer to pre-occlusion state), returns to .00181 | synthetic & natural violation-of-expectation both null |
| 5 | **Catastrophic forgetting is real; replay prevents it** | naive desk .146 → .237 vs replay (64 old samples kept) .142; wardrobe .199 → .055 | — |
| 6 | **Drive determines transfer** (pilot) | curiosity .180/.146 vs random .226/.206 on a frozen 59-transition probe (true<zero: 2/2 vs 0/2), n=2 per arm; static 3-drive probe: coverage .257 < curiosity .275 < random .403, but copy .238 still lower | pilot; "beats random", not "beats copy" |
| 7 | **Learned causal evidence gate (M1)** | segment boundaries 22/26; surprise B .489 > A .421 ≈ C .285; `M1_passed=false` | threshold heuristics failed 4×; gate not closed |
| 8 | **Real re-look loop**: mechanism works, perception does not | A15/B17 both turn 8.63° → 20.63° → 8.63°; identity similarity B17 .983 ≈ A15 .975 | not evidence of object permanence |

Dead ends are documented too: threshold-based occlusion detection (4 failures), residual action model, "progress" drive, violation-of-expectation, slots/mask grouping, self-vs-world motion — see §3 of the ledger.

## Repository layout

```text
code/        Python (flat imports via PYTHONPATH=code) + firmware + device tools
  bench.py / bench_config.json   manual experiment bench v5 (guided protocols, --relook)
  validate_run.py / audit_run.py data gates (S1–S3) and action–framediff audit
  analysis_abc.py / loop1_descriptor.py   A/B/C descriptor + reappearance descriptor
  life.py / evaluate_life.py / replay_head.py   online world-model runtime + frozen probe
  m1_gate*.py / relook.py / analyze_relook.py   learned causal evidence gate + re-look
  train.py / evaluate.py / viewer.py / models/sacp.py   stage-1 action-conditioned predictor (T6)
  stage2*.py / loop1_*.py / machine_v1.py / evidence_v2.py   phase experiments (incl. dead ends)
  models/online_world.py   LifeV1 online world model
  experiments/ · devices/ · firmware/claire_head/claire_head.ino
docs/        lab notes, verdicts and the value ledger (Chinese)
  report/      10-minute talk (HTML, notes, PDF)
  explainers/  three concept pages (story / conditions / flywheel)
hardware/    Head_original.step · part2.STL · part2_flip.3mf · printing guide (README.md)
data/        not fully in git: experiments/ and life/ (raw frames, weights) stay local;
             results/ (JSON + figures = evidence for every claim) is tracked
```

## Quick start (Windows / PowerShell)

```powershell
cd <repo> ; $env:PYTHONPATH="code"     # requires .venv with code/requirements.txt

# 1) manual experiment bench (close Windows Camera App first; MSMF backend)
.venv\Scripts\python.exe code\bench.py --config code\bench_config.json

# 2) data gate — PASS is required before a run enters analysis
.venv\Scripts\python.exe code\validate_run.py A5 B16 C2

# 3) A/B/C descriptor analysis
.venv\Scripts\python.exe code\analysis_abc.py

# 4) online world-model runtime (default drive: coverage) + frozen public-probe evaluation
.venv\Scripts\python.exe code\life.py --steps 80 --drive coverage --run-id life_new
.venv\Scripts\python.exe code\evaluate_life.py --run data\experiments\probe_world_001 `
    --models life_v1_curiosity_001 life_v1_random_001
```

Commands 1, 4 need the camera/gimbal (COM port, MF200) and the raw data under `data/`, which is not in git.

## Status and caveats

- **Small-n pilot study.** LifeV1 is n=2 per arm (effect 0.004–0.013); claims are "directional necessity", not scale laws.
- **One reproducibility debt.** The most-quoted descriptor numbers (A .814 / C .726 / B .572, and the oracle surprise derived from them) have no backing result file. Re-running the shipped script with the fixed test list yields A .362 / C .649 / B .477 (pre-registered prediction **fails**, test set includes 9 contaminated "WARN" A runs). A clean leave-one-out over the 4 clean A runs gives A .755 / C .695 / B .564 with large fold variance. Until the analysis protocol is unified and re-run, cite the 4/4 separation (finding 2), not the three numbers. Details in [docs/20-价值总账.md](docs/20-价值总账.md) §1.
- No claims about consciousness, general understanding, or cross-scene generalisation.
- Hardware: ESP32-S3 + 2× MG90S (pan/tilt) + MF200 UVC camera; see `hardware/README.md`.
