# STATE：当前状态

> 2026-11-07 23:40。只记事实，不记愿望。

## 唯一任务

> 不靠标签，只靠自己转、自己看，系统能不能从经验里长出一点对世界的理解。

## 已完成

- **硬件**：MF200 UVC（index 1）+ 2× MG90S + ESP32-S3 + 5V3A；X1C 重打 head，能装。
- **固件**：`firmware/claire_head` 已烧录；COM4；115200；`?` 回 `S,...`；Pan/Tilt 可动。
- **Arduino IDE**：2.3.10 便携版 `D:/Apps/Arduino IDE`；ESP32 核心 3.3.10-cn + ESP32Servo 3.2.1。
- **采集**：`experiments/collect_session.py`（grid/random/coverage；test/train split；实际角 + Δ 角 + 时间戳）。
- **长跑**：`experiments/overnight_collect.py`（分 chunk、冷却、磁盘/失败停机）。
- **手工 GUI**：`experiments/servo_gui.py` / `servo_gui.bat`。
- **协议/讲解/文献/报告/论文/视频**：见 `PLAN.md` 文档列表。
- **过时文档**：已移入 `docs/archive/`，不再作为主线。

## 数据状态

- 正式测试集：**未采**。
- 正式训练集：**未采**。
- `smoke_01` 已跑：机械/串口/角度通过，但画面有人员、亮度波动、grid 步长 40°，**不可用于正式数据**。
- 下一步必须先修场景/曝光/步长，重跑 10 步 smoke，再 200 步 test，再 1200 步 random。

## 未完成

- `T5`：训练 True/None/Shuffle、线性探针、图/表（见 `docs/tasks/T5-predictor-eval.md`）。
- 主动探索：覆盖驱动采集可跑；误差驱动未实现。
- 90 秒备用视频：未录。
- 课堂报告 PPT / 现场排练：未做。
- 论文：只有骨架，结果占位。

## 已知风险

1. MF200 在 DSHOW 后端曾出现黑屏；smoke 时先确认出图，必要时换 `--backend any/msmf` 或 USB 口。
2. 动作与帧可能对不齐：必须等到位 + 0.6s settle，并记录实际角。
3. 数据量/时间紧：11/9 必须冻结；主动探索可砍。
4. 小模型可能只记住训练轨迹：固定测试集 + 按 session 划分 + 3 seeds。
5. 头是重打的，装配公差/抖动需在 smoke 中确认。

## 下一步（严格顺序）

1. 10 步 smoke：确认相机、角度、方向、曝光。
2. 200 步固定测试集（单独 session）。
3. 1200 步随机训练集；训练 True/None/Shuffle；出 A/B。
4. 时间够再做覆盖驱动 vs 随机。
5. 11/9 冻结数字/图/结论，录 90 秒视频，排练。
