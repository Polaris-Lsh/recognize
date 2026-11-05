# Task T4：真实硬件闭环的第一触发

Owner: Claude（实现）
Planner / Integrator: DeepSeek
Reviewer: GPT / Codex
Stage: implement
Branch: impl/t4-hardware-trigger
Deadline: 2026-11-08 初步结果；11/10 报告

## 目标

用真实相机 + 两轴 MG90S + ESP32，采集 `(图像_t, 动作, 图像_t+1)`，训练一个无标签的小预测模型，验证：

1. 有动作时预测显著更好；
2. 打乱动作显著变差；
3. 未见角度仍有一定泛化；
4. 残差能标出“不是我造成的”变化（手/物体进入）。

不识别物体，不做图文对齐，不从零训练大模型。

## 交付

- `experiments/hardware_loop.py`
  - 连接相机 + 串口（`HeadClient`）；
  - 发送 `P,pan,tilt`，等状态到位 + 0.5s 稳定；
  - 采集 `(frame, actual pan/tilt, timestamp)`；
  - 保存 `data/hardware/frames/*.jpg` + `index.csv`；
  - 网格 9 位 + 随机跳转；300–500 对起步。
- `experiments/train_action_predictor.py`
  - 64×64/96×96 小 CNN encoder-decoder 或 ConvLSTM；
  - 输入 `(frame_t, pan, tilt)` → 预测 `frame_{t+1}`；
  - 对照：动作置零、动作打乱、无动作；
  - 训练曲线、预测可视化。
- `experiments/eval_action_model.py`
  - 训练/未见角度误差；
  - 动作 shuffle；
  - latent 线性解码 pan/tilt；
  - 手/物体进入残差；
  - 可选主动探索。
- `docs/research/T4-hardware-trigger.md`
  - 硬件照片、数据、曲线、失败、结论。

## 硬件

- MF200 UVC 1080p（640×480 即可）；
- 2× MG90S，Pan GPIO4 / Tilt GPIO5；
- ESP32-S3N8R2；5V3A 独立供电、共地；
- 固件 `firmware/claire_head/claire_head.ino` 已支持两轴；
- 支架：MakerWorld 3248719 / Thingiverse 7233469，或硬纸板/亚克力临时固定。

## 约束

- 先跑通 50 对 pilot，再采 300+；
- 用实际状态角，不用目标角；
- 固定光照/场景，不换环境；
- 不等 3D 打印才开工；临时固定先跑；
- 仿真只做 fallback，不替代硬件结果；
- 失败样本保留。

## 完成定义

- 真实图像+动作对齐，画面稳定；
- 动作条件模型 vs 无动作/打乱有可测差异；
- 至少 3 个失败样本/失败模式；
- 报告可用图 3–5 张 + 硬件照片；
- GPT 审查所需 SHA/命令写入交接卡。

## 测试/命令

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.hardware_loop --pilot
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.train_action_predictor --pilot
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.eval_action_model --pilot
```

## 交接

- Claude 完成 → GPT 审固定 SHA；
- GPT PASS/PASS WITH FIXES → DeepSeek 整合，更新 STATE/报告。
