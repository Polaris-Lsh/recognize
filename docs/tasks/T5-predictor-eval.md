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
data/experiments/<test_run>/index.csv
data/experiments/<test_run>/frames/
data/experiments/<train_run>/index.csv
data/experiments/<train_run>/frames/
```

- 测试集单独 session，不参与训练；
- 实际角 `pan/tilt`、相对 `dpan/dtilt`；
- 固定 `scene_id`、分辨率、等待时间。

## 交付

- `experiments/train_eval_predictor.py`
  - 读 train/test index；按连续帧构造 `(img_t, action, img_t+1)`；
  - 64×64 或 96×96，RGB/灰度固定；
  - 每帧 per-image 标准化；训练加亮度/对比度/gamma 随机增强（不改变动作标签）；
  - 小 CNN encoder-decoder 或 ConvLSTM；
  - 动作编码：归一化 + sin/cos（可选）；
  - 三个条件：True / None(action=0) / Shuffle(打乱 action)；
  - 3 seeds；同架构/参数量/步数；
  - 输出 `results/metrics.csv`、`results/predictions/*.png`、loss 曲线。
- `experiments/probe_action.py`
  - 从 True/Shuffle 模型 latent 线性回归 `dpan/dtilt`；
  - 输出 R²/MAE，按 seed。
- `experiments/plot_results.py`
  - 三柱误差图（均值+CI）；
  - 误差随 |dpan|/|dtilt| 曲线；
  - 最差 20 个预测样本。
- `docs/research/T5-results.md`
  - 数据量、训练配置、主结果、失败样本、结论。

## 约束

- 不加载 CLIP/DINO/检测器；
- 测试集绝不参与训练/调参；
- 训练/验证按 session 划分，不按帧打乱；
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
  --train data/experiments/train_random_01 \
  --test data/experiments/test_01 \
  --seeds 3
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.probe_action --run results/latest
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.plot_results --run results/latest
```

## 交接

Claude 完成 → GPT 审固定 SHA → DeepSeek 整合报告。
