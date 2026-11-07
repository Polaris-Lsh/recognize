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

- 夜间正式训练集：**10,010 帧 / 125 chunk**（wardrobe，01:00–06:00，单地点/单时段）。
- 正式测试集/多地点/多时段：**未采**。
- `smoke_01` 已跑：机械/串口/角度通过，但画面有人员、亮度波动、grid 步长 40°，**不可用于正式数据**；`smoke_02` 因 MF200 读帧失败未采到数据；根因是 **Windows Camera App 独占摄像头**，关闭后 MSMF/ANY/DSHOW 均恢复。`smoke_03` 10 步通过（小步、wall_time/hour 正常），但画面里有人，只能验收、不能当正式数据。
- 方案已改为**自然多场景 + 留出场景**：不等同于“清场静态桌面”；下一步直接在当前真实环境重跑 10 步 smoke，不清场，但记录 scene_id/光照/机位。
- 目标：3 个训练场景（dorm_desk / dorm_corner / classroom_or_corridor）+ 1 个留出场景 200 步；同场景留 100 步。

## 未完成

- 夜间 pilot 已完成 1 seed：A 成立（True 比 None 低 38.7%，Shuffle 更差）；B 不支持（True probe 不优于 None）。
- `T5` 正式版：多场景、3 seeds、time-aware/time-blind、跨场景/跨时段。
- C 外部运动残差：需要 `events.csv` 手动事件段。
- 主动探索：覆盖驱动采集可跑；误差驱动未实现。
- 90 秒备用视频：未录。
- 课堂报告 PPT / 现场排练：未做。
- 论文：只有骨架，结果占位。

## 已知风险

1. MF200 在 DSHOW 后端曾出现黑屏；MSMF 可用；smoke 先确认出图。
2. 动作与帧可能对不齐：必须等到位 + 0.6s settle，并记录实际角。
3. 数据量/时间紧：11/9 必须冻结；主动探索可砍。
4. 小模型可能只记住训练场景：必须留出场景测试；同场景/跨场景分开报。
5. 头是重打的，装配公差/抖动需在 smoke 中确认。
6. 自然场景有人/物运动：记录 `events.csv`，不静默删除；C 分析用。

## 下一步（严格顺序）

1. 10 步自然场景 smoke（不清场）：确认相机、角度、方向、曝光/拖影。
2. 3 个训练场景各 300–500 步；留出场景 200 步 + 同场景 100 步。
3. 多场景训练 True/None/Shuffle；同场景/跨场景 A/B；C 残差。
4. 时间够再做覆盖驱动 vs 随机。
5. 11/9 冻结数字/图/结论，录 90 秒视频，排练。
