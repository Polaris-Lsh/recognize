# Claire：从自身动作经验里长出视觉理解

> **唯一任务：不靠标签，只靠自己转、自己看，系统能不能从经验里长出一点对世界的理解。**
> 不是复现某篇论文；文献只提供工具和参照。

一个真实的二轴摄像头云台 + 一个小预测模型 + 一套可证伪的对照。

## 现在在做什么

- 硬件：MF200 UVC + 2× MG90S + ESP32-S3 + 5V3A；
- 每步：发角度 → 等到位 → 等 0.6s → 拍一帧；
- 数据：`(图像_t, Δpan, Δtilt, 图像_t+1)`，记录实际角，不用目标角；
- 模型：小 CNN/ConvLSTM，从零训练，不加载 CLIP/DINO/检测器；
- 三对照：**True / None / Shuffle**；
- 探针：表征能否线性解码动作；
- 探索：随机 vs 覆盖/误差驱动（时间够）。

## 当前状态（2026-11-07）

- 固件已烧录；COM4；`?` 回 `S,...`；两轴可动。
- 正式数据**尚未采集**。
- 采集/长跑脚本已就绪；训练/评估任务 T5 待实现。
- 过时文档已归档到 `docs/archive/`。

## 快速开始

```powershell
cd D:\Dev\maybe-useful\recognition

# 10 步 smoke：先确认相机、角度、方向、曝光
.\.venv\Scripts\python.exe -m experiments.collect_session `
  --port COM4 --camera 1 --backend msmf --steps 10 `
  --split val --strategy random --max-step 12 --run-id smoke_02 --scene dorm_a

# 固定测试集：200 步，单独 session，永不训练
.\.venv\Scripts\python.exe -m experiments.collect_session `
  --port COM4 --camera 1 --backend msmf --steps 200 `
  --split test --strategy random --max-step 12 --run-id test_01 --scene dorm_a

# 主随机经验：1200 步
.\.venv\Scripts\python.exe -m experiments.collect_session `
  --port COM4 --camera 1 --backend msmf --steps 1200 `
  --split train --strategy random --max-step 12 --run-id train_random_01 --scene dorm_a
```

数据在 `data/experiments/<run_id>/`：`protocol.json`、`index.csv`、`frames/`。

## 文档地图

| 文件 | 作用 |
|---|---|
| `PLAN.md` | 当前执行路径与时间 |
| `STATE.md` | 事实状态、风险、下一步 |
| `docs/实验方案-正式.md` | 预注册协议：A/B/E、三对照、数据规范 |
| `docs/实验讲解手册.md` | 每阶段目的/数据/结论/口播 |
| `docs/文献地图.md` | 按问题找论文，不按论文找答案 |
| `docs/自动化与自主探索.md` | 长跑架构、主动探索的三种原理 |
| `docs/报告-叙事与互动-v2.md` | 现场报告：人先体验→设备同做→对照→边界 |
| `docs/论文骨架-v1.md` | 论文雏形：摘要/相关工作/方法/结果 |
| `docs/视频演示脚本.md` | 90 秒备用视频分镜 |
| `docs/实验日志.md` | 每轮实验记录 |
| `docs/3D打印参数-X1C.md` | X1C 打印参数 |
| `docs/archive/` | 过时方案，只作历史 |

## 边界

- 单场景、小数据、二轴、像素级预测；
- 不做物体识别/语义/语言/完整世界模型；
- 不声称意识、通用理解、跨场景泛化；
- 成功不必须是正面：干净的否定同样是结果。

## 硬件/环境

- ESP32 COM4（CH343）；MF200 camera index 1；内置 camera 0；
- Arduino IDE：`D:/Apps/Arduino IDE`；ESP32 core 3.3.10-cn；ESP32Servo 3.2.1；
- PyTorch 2.11+cu128（RTX 5070）；timm 1.0.31；scikit-learn 1.9.1。
