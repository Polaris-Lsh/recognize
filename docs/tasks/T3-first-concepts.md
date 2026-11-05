# Task T3：模拟环境的第一概念（First Concepts，fallback）

> **2026-11-05：报告提前到 11/10，且硬件是硬要求。T3 降为 fallback/补充；主线是 `T4-hardware-first-trigger.md`。**

Owner: Claude（实现）
Planner / Integrator: DeepSeek
Reviewer: GPT / Codex
Stage: implement
Branch: impl/t3-first-concepts
Deadline: 2026-11-08 出初步结果；11/10 报告

## 目标

在 PyBullet 桌面模拟里，用 DINOv2（冻结、无图文对齐）+ 动作条件世界模型 + 主动探索，做 5 天 pilot：

> 纯预测 + 主动探索，能否让物体位置/遮挡/自我运动这些概念在 latent 里自发出现？

不训练基础模型；不跑真实机器人；标签只用于探针，不参与训练。

## 交付

- `experiments/sim_tabletop.py`
  - 60×40cm 桌面；红方块/绿球/蓝圆柱；Pan ±45°、Tilt 20–60°；
  - 5 动作；随机物体运动；挡板遮挡；
  - 渲染 128×128；记录 RGB、动作、物体状态（仅评估用）。
- `experiments/collect_sim.py`
  - 随机/固定扫描/主动探索三种采集策略；
  - 先 2k pilot，再 10k frames。
- `experiments/train_world_model.py`
  - DINOv2-S/14（timm，冻结）特征；
  - GRU/小 Transformer 预测 `z_{t+1}`；
  - latent MSE；可选多步；
  - 保存 checkpoint/曲线。
- `experiments/active_explore.py`
  - ensemble 方差/预测误差选择动作；
  - 与随机/固定扫描对照。
- `experiments/probe_concepts.py`
  - 线性/ridge 回归：物体位置/速度 R²；
  - 逻辑回归：存在/遮挡 accuracy；
  - 动作条件残差：self vs external AUC；
  - 主动 vs 随机：达到同性能所需帧数。
- `docs/research/T3-first-concepts.md`：方法、结果、失败、限制。

## 依赖

- torch + torchvision（CUDA 12.8，RTX 5070 8GB）
- pybullet
- timm（DINOv2-S/14: `vit_small_patch14_dinov2.lvd142m`）
- scikit-learn
- 现有 OpenCV/numpy

## 约束

- **不做图文对齐**；
- **DINOv2 冻结**；只训练 predictor/active policy；
- 标签只用于探针评估；
- 先 10k 帧，不够再加；不要一上来 50k；
- 结果不好也记录，不篡改；
- 报告里明确“DINOv2 是接近原生，不是从零原生”。

## 完成定义

- 模拟场景能稳定渲染/采集；
- 训练曲线 + probe 结果 + 主动 vs 随机对比；
- 至少 3 个失败样本/失败模式；
- 报告可直接用的图 3–5 张；
- GPT 审查所需 commit SHA/命令写入交接卡。

## 测试/命令

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.sim_tabletop --smoke
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.collect_sim --frames 2000 --policy random
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.train_world_model --pilot
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.probe_concepts --pilot
```

## 交接

- Claude 完成 → GPT 审固定 SHA；
- GPT PASS/PASS WITH FIXES → DeepSeek 整合，更新 STATE/报告。
