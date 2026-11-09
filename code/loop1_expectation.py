r"""环1 预期机制：EHB（信念冻结）vs EMA（信念漂移）。

口径：非参数百分位。每个 run 内，揭幕帧(170:185)的信念距离
在该 run 全程(30:299)距离分布中的百分位（0-1）。
跨 run 用 3 vs 3 排名比较。无比值、抗静态 run。
预测（预注册）：violation 揭幕百分位 > consistent；EHB 差距 > EMA 差距。
"""
from __future__ import annotations

import json
import numpy as np
import torch

from stage2 import TemporalWorld, OUT, DEVICE
from stage2b_experiments import load_run, rollout

CONS = ["e21b_consistent_002", "e21b_consistent_003", "e21b_consistent_004"]
VIOL = ["e21b_violation_001", "e21b_violation_002", "e21b_violation_003"]


def cosdist(v, ref):
    return 1 - torch.nn.functional.cosine_similarity(v, ref.unsqueeze(0), dim=1).numpy()


def percentile_of(d_all, d_window):
    r = np.argsort(np.argsort(d_all))  # ranks 0..N-1
    pr = r / max(1, len(d_all) - 1)
    return float(pr[:len(d_window)][-len(d_window):].mean()) if False else float(np.mean([pr[i] for i in range(len(d_window))]))


def analyze(z, alpha=0.1):
    b_hold = z[40:70].mean(0)
    d_ehb = cosdist(z, b_hold)                       # frozen-belief distance, frames 0..

    b = z[30].clone()
    d_ema = []
    for t in range(30, len(z)):
        b = alpha * z[t] + (1 - alpha) * b
        d_ema.append(float(1 - torch.nn.functional.cosine_similarity(z[t].unsqueeze(0), b.unsqueeze(0))))
    d_ema = np.array(d_ema)                          # frames 30..

    # whole-run reference distributions (frames 30..299)
    ehb_all = d_ehb[30:]
    ema_all = d_ema                                  # already from 30
    reveal_slice = slice(140, 155)                   # frames 170:185 -> index 140:155 in [30:]
    ehb_rev = ehb_all[reveal_slice]
    ema_rev = ema_all[reveal_slice]

    def pctl(d_all, d_win):
        order = np.sort(d_all)
        return float(np.mean([np.searchsorted(order, x) / max(1, len(order)) for x in d_win]))

    return {
        "EHB_reveal_pct": pctl(ehb_all, ehb_rev),
        "EMA_reveal_pct": pctl(ema_all, ema_rev),
    }


def main():
    model = TemporalWorld().to(DEVICE)
    model.load_state_dict(torch.load(OUT / "temporal_world_v2.pt", map_location=DEVICE))
    model.eval()
    res = {"consistent": {}, "violation": {}}
    for label, names in [("consistent", CONS), ("violation", VIOL)]:
        for name in names:
            f, a, ph = load_run(name)
            h, _, z = rollout(model, f, a)
            res[label][name] = analyze(z)

    def agg(d, key):
        v = [x[key] for x in d.values()]
        return {"mean": round(float(np.mean(v)), 3), "per_run": [round(x, 3) for x in v]}

    summary = {}
    for key in ("EHB_reveal_pct", "EMA_reveal_pct"):
        c, v = agg(res["consistent"], key), agg(res["violation"], key)
        summary[key] = {"consistent": c, "violation": v,
                        "effect": round(v["mean"] - c["mean"], 3),
                        "violation_gt_consistent": v["mean"] > c["mean"]}
    summary["mechanism_gain"] = round(summary["EHB_reveal_pct"]["effect"] - summary["EMA_reveal_pct"]["effect"], 3)
    res["summary"] = summary
    (OUT / "loop1_ehb.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
