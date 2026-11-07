# Task T5：预测模型 + 三对照评估

Owner: Claude（实现）
Planner / Integrator: DeepSeek
Reviewer: GPT / Codex
Stage: implement
Branch: impl/t5-predictor-eval
Depends on: 采集数据（`experiments/collect_session.py`）

## 目标

从真实二轴数据训练小预测模型，跑 True / None / Shuffle 三对照，输出报告可直接用的数字/图。

## 输入

```text
data/experiments/<train_scene_1>/
data/experiments/<train_scene_2>/
data/experiments/<train_scene_3>/
data/experiments/<heldout_scene>/     # test, never train
data/experiments/<same_scene_test>/   # optional same-scene test
```

- 训练场景与留出场景按 `scene_id` 分开；
- 留出场景绝不参与训练/调参；
- 实际角 `pan/tilt`、相对 `dpan/dtilt`；
- `wall_time/hour` 作为内部时钟；place 标签只用于评估，不输入；
- `events.csv`（外部运动/遮挡时间段）只用于 C 分析，不进模型。

## 交付

- `experiments/train_eval_predictor.py`
  - 读 train/test index；按连续帧构造 `(img_t, action, img_t+1)`；
  - 64×64 或 96×96，RGB/灰度固定；
  - 每帧 per-image 标准化；训练加亮度/对比度/gamma 随机增强（不改变动作标签）；
  - 优先从零训练小 autoencoder + latent predictor；像素 decoder 作为辅助；
  - 小 CNN/ConvLSTM；不加载任何预训练权重；
  - 动作编码：归一化 + sin/cos（可选）；
  - 时间编码：`(sin(2πh/24), cos(2πh/24))`；同时跑 time-aware / time-blind；
  - 三个条件：True / None(action=0) / Shuffle(打乱 action)；
  - 3 seeds；同架构/参数量/步数；
  - 输出 `results/metrics.csv`（同场景/跨场景分开）、`results/predictions/*.png`、loss 曲线。
- `experiments/probe_action.py`
  - 从 True/Shuffle 模型 latent 线性回归 `dpan/dtilt`；
  - 输出 R²/MAE，按 seed。
- `experiments/plot_results.py`
  - 同场景/跨场景三柱误差图（均值+CI）；
  - 误差随 |dpan|/|dtilt| 曲线；
  - 最差 20 个预测样本。
- `experiments/analyze_surprise.py`
  - 按 `events.csv` 比较自己运动段 vs 外部运动/遮挡段残差；
  - 输出 `results/surprise.csv` / 图。
- `experiments/visualize_latent.py`
  - 对 latent 做 PCA/UMAP，按 place/time 着色；
  - 不把 place/time 输入模型；只用于看结构是否自己出现；
  - 输出 `results/latent_place.png`、`results/latent_time.png`。
- `docs/research/T5-results.md`
  - 数据量、训练配置、主结果、失败样本、结论。

## 约束

- 不加载 CLIP/DINO/检测器；
- 测试场景绝不参与训练/调参；
- 训练/验证按 scene/session 划分，不按帧打乱；
- 同场景/跨场景结果分开报，不混成一个“成功”；
- 先跑通小数据，再扩；
- 结果不好也写，不篡改；
- 不把预测误差说成“理解”。

## 完成定义

- `metrics.csv` 含 True/None/Shuffle 的 MSE/MAE、均值、CI；
- 线性探针 R²/MAE；
- 3 张报告图；
- 失败样本 ≥10 张；
- 报告能直接引用。

## 命令

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.train_eval_predictor \
  --train data/experiments/train_dorm_desk data/experiments/train_dorm_corner data/experiments/train_classroom \
  --test-heldout data/experiments/test_heldout \
  --test-same data/experiments/test_same_scene \
  --seeds 3
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.probe_action --run results/latest
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.plot_results --run results/latest
```

## 交接

Claude 完成 → GPT 审固定 SHA → DeepSeek 整合报告。
