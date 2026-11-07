# Task T1：手指指认的“那里”（暂停，候选 v1）

> **2026-11-04：书豪认为“那里”作为第一切口太社会化。T1 暂停，不按本任务开工。**
> 当前候选见 `docs/第一触发-实验设计.md`：先学“哪些变化是我造成的”，再谈“那里”。

Owner: Claude（实现）
Planner / Integrator: DeepSeek
Reviewer: GPT / Codex
Stage: paused
Branch: impl/t1-there
Depends on: 无（内置摄像头可先跑手指；外接相机 11/5 到）

## 目标

实现课程切口 A 的最小闭环：

```text
手指指桌面一点
  → MediaPipe 手部关键点
  → 指认方向 + 桌面平面
  → 世界坐标“那里”
  → Pan 转动/短暂遮挡后仍能投影回来
```

不依赖物体类别标签；不识别“杯子/四面体”。

## 不在范围内

- 不做物体检测/分类；
- 不做 SLAM/深度/双目；
- 不做机械臂/焊接；
- 不做从零训练视觉模型；
- 不做两轴/移动底盘。

## 输入

- MediaPipe HandLandmarker 模型：
  `D:/Dev/maybe-useful/recognition/models/hand_landmarker.task`
  下载：
  `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- 无标定垫。相机/头固定在同一底座；桌面就在固定高度，换桌子只要底座放平。
- 底座几何：相机高度、俯仰、Pan 零位（一次测量，存 `mount.json`）。
- 可选自然自标定：同一手指点在多个 Pan 角下的多视角，拟合平面/指认偏差，不用标记物。
- 现有相机/舵机/固件；外接相机 11/5 到，内置摄像头先跑手指。
- `claire/geometry.py`、`claire/world_lock.py`、`devices/head_client.py`。

## 交付

- `claire/pointing.py`
  - MediaPipe Tasks HandLandmarker 封装；
  - 指认手势判定（食指伸展、其余弯曲）；
  - MCP(5)→tip(8) 方向；
  - 低置信度/边缘/多人处理。
- `claire/table.py`
  - `MountModel`：从底座几何/一次测量得到相机高度、俯仰、Pan 零位；
  - 桌面平面固定于底座；换桌子不重标；
  - 可选 `PointingCorrector`：同一手指点多 Pan 角自标定，不用标记物。
- `claire/there.py`
  - `ThereMemory`：世界点 (x,y)、不确定性、最后观测时间；
  - 当前 Pan 姿态投影；
  - 遮挡/丢失时保留世界点，标 `UNCERTAIN`；
  - 不包含物体类别。
- `run_there.py`
  - 相机/头部/手指/底座几何/“那里”叠加；
  - 键位：`m` 记录底座几何、`c` 可选自标定、`r` 重置、`q` 退出；
  - 记录 JSONL：时间、pan、指尖、桌面点、误差、状态。
- 单元测试：
  - 指认方向/手势判定（合成关键点）；
  - 底座平面/射线-平面/姿态投影；
  - ThereMemory 投影/遮挡；
  - 可选自标定。
- `docs/research/T1-there.md`：真实数据、失败样本、教室注意事项。

## 约束

- 单目、桌面平面；不承诺空中 3D 点。
- 手指指认是近似；必须有点击/激光 fallback 接口。
- 不把颜色/物体类别写进核心逻辑。
- 使用现有库；不重写 SLAM/检测。
- 先在内置摄像头验证手指，再换外接相机。

## 完成定义

- 手指指向桌面一点，系统给出世界坐标与画面标记；
- 头转动后，标记仍在世界点（像素随姿态变）；
- 短暂遮挡（手/纸）后，世界点保留，标 `UNCERTAIN`，不跳；
- 指另一个点，标记切换；
- 提供硬编码 vs 学习校正的对比入口；
- GPT 审查所需 commit SHA 与测试命令写入交接卡。

## 测试

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
```

## 交接

- Claude 完成 → GPT 审固定 SHA；
- GPT PASS/PASS WITH FIXES → DeepSeek 合并 `task/t1-there` / `main`，更新 STATE。
