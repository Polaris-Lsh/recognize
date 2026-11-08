# 架构 v2：场景表征 + 动作动力学 + 实时可视化

> 2026-11-08。不是“完美架构”，是**最小可扩展、每层可替换**的基础。
> 目标：让模型同时长出“画面结构”和“动作后果”，而不是只会背动作。

## 0. 先修正上一版的问题

上一版 pilot 的模型：

```text
image_t + action -> CNN -> image_{t+1}
```

问题：

1. encoder 只服务预测，**没有重建/场景结构目标**，latent 可以只保留低频运动线索；
2. 动作在 decoder 才注入，B 探针自然测不到“动作表征”；
3. None 模型仍能从当前帧 + 数据平均转移产生视角变化，不能把“有变化”当“懂动作”；
4. 没有 copy/mean/static 基线，A 可能被平凡解污染；
5. 没有实时可视化，无法看“它到底在看什么”。

## 1. 分层

```text
Sensors        相机、舵机状态、时间戳
  ↓
Recorder       原始帧 + 动作 + 事件 + 元数据（不喂标签）
  ↓
Perception     encoder E / decoder G：场景表征、重建、attention/slot
  ↓
Dynamics       z_t + a_t -> z_{t+1}；action-conditioned
  ↓
Evaluator      A/B/C/D/E + copy/mean/static 基线 + 失败分类
  ↓
Viewer         真实画面 + 重建 + 预测 + 误差热图 + attention
  ↓
Orchestrator   采数/训练/评估/在线更新/冻结
```

**硬边界**

- 固件只执行动作，不跑模型；
- Viewer 只读模型输出，不训练；
- 训练进程不直接控制舵机；
- 地点/时间标签只进 Evaluator，不进模型输入。

## 2. 表征与动力学分开

### Perception

```text
z_t = E(image_t)
x̂_t = G(z_t)
```

目标：

- 重建当前帧（保留场景结构）；
- 对比/时序一致性（同一场景不同视角的 latent 不要崩）；
- attention/slot map（先做 attention，Slot Attention 作为可选升级）。

**关键**：重建不是最终目标，是防止 encoder 只学动作线索的约束。

### Dynamics

```text
ẑ_{t+1} = D(z_t, a_t)
x̂_{t+1} = G(ẑ_{t+1})
```

- True：真实 action；
- None：action=0（单独训练）；
- Shuffle：动作与画面错配（跨 run 打乱，避免同 run 偶然对齐）。

### 损失

```text
L = L_recon(x_t, x̂_t)
  + λ1 * L_pred(x_{t+1}, x̂_{t+1})
  + λ2 * L_latent(ẑ_{t+1}, z_{t+1})
  + λ3 * L_contrastive(z_t, z_t+)
```

- 不加载 CLIP/DINO/ImageNet；
- 不训练 action probe 当主损失；
- λ 先用小值，避免预测压过重建。

## 3. 输出契约（Viewer 用）

```json
{
  "frame_id": 123,
  "image": "rgb",
  "reconstruction": "rgb",
  "prediction": "rgb",
  "error_map": "heatmap",
  "attention": "grayscale",
  "pan": 12.3,
  "tilt": -4.1,
  "dpan": 1.2,
  "dtilt": -0.3,
  "mse": 0.011,
  "model_version": "night_pilot",
  "mode": "true|none|shuffle"
}
```

## 4. 实时可视化

### 第一版（今天/明天）

OpenCV 窗口，4 格：

```text
[真实画面 + attention 叠加] [重建]
[预测下一帧]               [误差热图]
```

HUD：

- FPS、模型版本、True/None/Shuffle；
- 当前动作、实际角；
- 当前 MSE；
- 录制状态。

### 第二版（报告前）

FastAPI + MJPEG/WebSocket：

- 浏览器/头显打开 `http://<laptop>:8000`；
- 同一套 overlay，HUD 用 JSON；
- 为头显预留：立体左右眼时只复制同一帧，不假装 3D。

### 不做的

- 不在 Viewer 里训练；
- 不做“识别框”冒充语义分割；
- 不把 attention 说成 object segmentation；只叫 attention/slot。

## 5. 在线更新

不要每帧 SGD。推荐：

```text
每 N=200 帧：
  从 replay buffer 取最近 + 固定 anchor
  小学习率更新
  在固定 probe 上评估
  若变差 -> 回滚 checkpoint
  否则保存新版本
```

- 演示/采数时冻结模型；
- 在线更新只在“实验模式”开；
- 记录每次更新的 version、loss、probe。

## 6. 失败分析（实验前就排除）

| 类别 | 可能原因 | 对照/排除 |
|---|---|---|
| 平凡解 | copy 上一帧、mean frame | copy/mean/static 基线 |
| 动作对齐 | 时间戳错位、settle 不够 | action shift ±1/±2 帧；看误差曲线峰值 |
| 数据泄漏 | 同 run 相邻帧进 train/test | 按 run/scene 划分 |
| Shuffle 构造 | 同 run 动作偶然对齐 | 跨 run shuffle |
| 表征崩溃 | latent 方差→0 | 监控 latent std / 重建 |
| 过拟合 | 训练好测试差 | held-out run/scene、3 seeds |
| 环境变化 | 人/灯/遮挡 | events.csv、C 分析 |
| 评价偏差 | 只看 MSE、不看 copy | 报 copy/mean、按转角分层 |

## 7. 目录与接口

```text
claire/
  perception.py      E/G, attention
  dynamics.py        D(z,a)
  losses.py
  viewer.py          OpenCV/FastAPI overlay
  online.py          replay + periodic update
experiments/
  collect_session.py
  train_v2.py
  evaluate_v2.py
  visualize_live.py
results/
  <run_id>/
    config.json
    metrics.json
    checkpoints/
    figures/
```

## 8. 验收

- copy baseline 必须报；模型不能只比 None 好、却比 copy 差；
- action shift 曲线要有峰值在 0；
- 跨 run 测试，不能同 run 泄漏；
- Viewer 延迟 <200ms（320×240，单模型）；
- 在线更新不破坏 anchor probe；
- 失败 run 保留，不静默删。

## 9. 一句话

> 先把“看见的结构”和“动作的后果”拆开，再让它们在一个可观测的闭环里互相约束；不要用一个 MSE 把两者混在一起。
