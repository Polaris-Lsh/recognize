# Task E1：真实 World Lock 运行时

Owner: Claude（实现）
Planner / Integrator: DeepSeek
Reviewer: GPT / Codex
Stage: implement
Branch: impl/e1-world-lock
Depends on: E0 标定完成

## 目标

在真实单轴 Pan 头上跑通：

```text
相机帧 + 最近头部 Pan 角
  → 单目标观测
  → WorldLock（hold）
  → MotionAttributor（SELF / OBJECT / MIXED / OCCLUDED）
  → world ring / pixel ghost / 遮挡虚影
  → 会话记录
```

现场可切换 `world lock / pixel lock`，并记录两类误差；屏幕明确显示“自身运动”还是“物体运动”。

## 不在范围内

- 不做纯视觉自运动估计（自身运动来自舵机状态）；
- 不做运动预测、手部、多目标、在线学习；
- 不做自然物体通用检测（先用高对比目标）；
- 不设验收阈值；只报告误差和失败样本。

## 输入

- E0 的 `pan_calibration.json`（零位、pan 增益、FOV/主点）；
- 相机 UVC 与 ESP32 串口；
- 目标：绿色哑光四面体；照片估计 HSV 起点 `H 58–85, S≥66, V≥67`，运行时用更宽的 `[50,70,50]–[90,255,255]` 再按现场调；
- 相机：32×32mm 板，四角孔 28×28mm，中央孔 18mm，约 40g；
- `claire/world_lock.py`、`claire/geometry.py`、`claire/recording.py`；
- `docs/技术路线.md`。

## 交付

- `claire/observation.py`：颜色/对比度单目标检测；
- `claire/attribution.py`：SELF / OBJECT / MIXED / OCCLUDED 规则归因；
- `run_world_lock.py`：实时入口，键位 `w/p` 切换、`r` 重置、`q` 退出；
- world ring / pixel ghost / 遮挡虚影 / 归因标签；
- （stretch，基线稳定后）`PROBING`：低置信度时执行一次已知小幅转头，比较静止世界预期与实际位移；仍不确定输出 `UNKNOWN`；
- 每帧记录：时间、pan、观测、世界角、置信度、不确定性、归因、是否遮挡；
- 单元测试：检测器、归因规则、运行时状态机/投影/键位切换；
- `docs/research/E1-world-lock.md`：真实数据与失败记录。

## 约束

- 只使用最近头部状态；先记录时间差，不在第一天做复杂插值。
- 相机 `CAP_PROP_BUFFERSIZE=1`，减少缓冲延迟。
- 世界角与叠加像素误差分开记录。
- 颜色阈值可配置，不硬编码到运行时逻辑。

## 完成定义

- 真实相机画面中目标可见时 world ring 跟住；
- 切到 pixel lock 后目标仍在画面时环不跟世界；
- 遮挡后 world ghost 留在世界投影位置，揭开后校正；
- 数据可回放，失败样本保留；
- GPT 审查所需 commit SHA 和测试命令写入交接卡。

## 测试

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
```

## 交接

- Claude 完成 → GPT 审固定 SHA；
- GPT PASS/PASS WITH FIXES → DeepSeek 合并 `task/e1-world-lock` / `main`，更新 STATE。
