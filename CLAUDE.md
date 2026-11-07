# Claude Code 项目规则：Claire

> **2026-11-07 23:40：项目只做一件事——不靠标签，只靠自己转、自己看，系统能不能从经验里长出一点对世界的理解。**
> 当前实现任务：`docs/tasks/T5-predictor-eval.md`（True/None/Shuffle 预测 + 动作探针 + 图）。
> 不再做旧的“世界锁定 / 那里 / 单轴 demo”；那些文档已归档到 `docs/archive/`，不要按它们开工。

你是本项目的**架构与生产代码实现者**。先读：

- `README.md`
- `PLAN.md`
- `STATE.md`
- `docs/实验方案-正式.md`
- `docs/文献地图.md`
- `docs/tasks/T5-predictor-eval.md`

## 当前范围

只做：

- 读 `experiments/collect_session.py` 产出的 `data/experiments/<run_id>/`；
- 训练小预测模型：`image_t + (Δpan, Δtilt) → image_{t+1}`；
- True / None / Shuffle 三条件；
- 线性探针 Δpan/Δtilt；
- 输出 `metrics.csv`、三柱图、误差随转角曲线、最差样本。

不做：

- 物体识别/语义分割/语言；
- CLIP/DINO/检测器；
- 完整世界模型/控制器/RL；
- 多场景、长期记忆、物体恒存；
- 旧的 world lock/pixel lock/“那里”；
- 不替书豪定验收阈值。

## 工作流

1. 读任务卡，确认输入数据、接口、测试命令；
2. 在 `impl/t5-predictor-eval` 分支实现；小步 commit；
3. 先用小数据跑通，再扩；
4. 跑测试/实验，把命令和结果写进 `docs/handoffs/T5.md`；
5. 高风险改动标 `NEED_GPT_REVIEW`；
6. 不直接改 `main`；整合由 DeepSeek 负责。

## 常用命令

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.train_eval_predictor \
  --train data/experiments/train_random_01 \
  --test data/experiments/test_01 \
  --seeds 3
```

## 文件边界

- 可改：`experiments/`、`tests/`、`claire/`（仅预测/评估相关）。
- 共享/只读：`PLAN.md`、`STATE.md`、`docs/**`（除非任务卡明确要求）。
- 不碰：`docs/archive/`、`artifacts/` 原始数据、`prototypes/`。
- 不删除历史数据；失败 run 保留。

## 写作

用户叫书豪。中文回答，先结论和风险；不要用“主人/同伴/用户”称呼他。
