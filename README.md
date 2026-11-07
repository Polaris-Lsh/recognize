# Claire / Stand With Me

> **11/12 唯一交付：自运动下的世界锁定记忆。** 相机随头动，静止物体在画面中移动，系统仍把物体保持在世界坐标中。预测、学习、多目标等只作为后续实验储备。

一个可观察、可检验的桌面认知体原型。

Claire 不把检测框钉在像素上。她用头部姿态把观测转换到世界方位角，维持对象信念，再把信念投影回当前画面。观众可以直接对照：**world lock 贴住物体，pixel lock 随画面漂走。**

## 当前已实现

- `claire/geometry.py`：相机内参、头部姿态、像素 ↔ 世界方位角、姿态单应。
- `claire/world_lock.py`：已知头部姿态下的世界锁定对象记忆，以及像素锁定对照基线。
- `claire/ego_motion.py`：自身运动补偿与残差运动高亮；头动不高亮，环境运动才高亮。
- `claire/belief.py`：带时间戳的对象信念；本期只用 `hold`。
- `claire/visualization.py`：单画面信念叠加，为 AR 语义层预留。
- `claire/recording.py`：会话数据 JSONL 记录，支持回放、失败分析与后续 Stark 长线。
- `run_ego.py`：当前唯一实时入口；Ego 高亮，可接 ESP32 头部串口。
- `firmware/claire_head/`：最小头部固件（支持两轴，本期只接 Pan），P,pan,tilt / S,ms,... 协议。
- `hardware/`：3D 打印单轴 Pan 云台、转盘、32×32 相机转接板（STL + SCAD）。
- `experiments/head_motion.py`、`experiments/ego_motion_demo.py`：无硬件合成对照。

## 当前限制

- 世界坐标链路只有纯数学与合成验证，**尚未在真实云台上闭环**。
- 实时视觉还没有接自然目标检测；当前 `run_ego.py` 只验证自运动补偿与环境运动高亮。
- 内置相机可出画面，但很暗、雾感强、逆光；最终头必须用轻量 UVC 模组。
- 头部固件和串口协议只经过软件测试，尚未烧录真实 ESP32。
- 3D 打印件尚未实机装配；舵机耳片孔距、相机孔距需到货复核。
- 当前不是深度世界模型，不宣称所有场景有效。

## 快速开始

需要 Python 3.12：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

### Ego 高亮（本期主界面）

```powershell
# 无头部：零姿态，真实环境运动被高亮
.venv/Scripts/python.exe run_ego.py

# 接上 ESP32 头部：用实际姿态补偿自身运动
.venv/Scripts/python.exe run_ego.py --head-port COM5 --hfov 100
```

没有头部时，相机动了会被当成环境运动，这是诚实的；接上头部后，静止世界应大幅抵消。

### 记录数据

```powershell
.venv/Scripts/python.exe run_ego.py --record
```

生成 `artifacts/sessions/<session_id>/`：`metadata.json`、`frames.jsonl`、`events.jsonl`、`summary.json`。

### 世界锁定合成实验

```powershell
python -B -m experiments.world_lock_synthetic
python -B -m experiments.plot_world_lock
```

输出 `artifacts/world_lock_synthetic.csv` 和 `.png`。当前 240 帧、0.8 像素噪声下：全部帧 world lock 0.165° / pixel lock 2.030°；遮挡段 world lock 0.040° / pixel lock 12.142°。详细解释见 [docs/研究日志.md](docs/研究日志.md)。

姿态偏差/延迟实验：

```powershell
python -B -m experiments.pose_error_synthetic
```

结果表明 **恒定姿态偏差会在画面叠加中互相抵消**：偏差 2° 时可见段叠加误差仍是 0.00px，但世界角误差是 2.00°。所以“看起来贴住”不等于“世界坐标正确”，标定时必须有独立参照。详见研究日志 RQ2。

## 测试与实验

```powershell
python -B -m unittest discover -s tests -v
python -B -m experiments.head_motion
python -B -m experiments.ego_motion_demo
```

测试覆盖当前世界锁定链路：信念、几何、世界锁定、姿态单应、Ego 补偿、叠加渲染、串口协议与会话记录。

## 项目地图

```text
claire/
  geometry.py        像素 ↔ 世界角、头部姿态
  world_lock.py      世界锁定记忆与像素锁定对照
  ego_motion.py      自运动补偿与环境运动高亮
  belief.py          对象信念（世界锁定下一步接入）
  visualization.py   单画面信念叠加
  recording.py       会话数据记录/回放
firmware/claire_head/  最小两轴头固件
hardware/              3D 打印单轴 Pan 云台与相机转接板（STL + SCAD）
experiments/            头动、Ego、世界锁定合成对照
run_ego.py             当前唯一实时入口
FUTURE.md              痛点 → 后续能力 → Stark 长线（RSI 不在本课程）
docs/研究日志.md         RQ、方法、结果、不能证明什么
docs/技术路线.md         真实闭环：标定 → 检测 → 运行时 → 遮挡 → 数据
docs/视觉系统路线.md      Claire 的视觉分层与课程切口候选
docs/实验方案-正式.md      预注册协议：A/B/E、True/None/Shuffle、数据规范
docs/实验讲解手册.md        每阶段目的/数据/结论/口播，保证你能讲
docs/自动化与自主探索.md    长跑架构、安全边界、主动探索的三种原理
docs/舞台演示-v1.md         3–5 分钟设备上台脚本、互动、故障预案
docs/论文对照-WorldModels.md 锚点论文：复现核心假设，不冒充完整复现
docs/报告-叙事与互动-v2.md  正式报告：人先体验→设备同做→三对照→主动探索
docs/报告-课堂版-v1.md     旧版方法论报告（已被 v2 取代）
docs/论文骨架-v1.md        论文雏形：摘要/相关工作/方法/结果/边界
docs/硬件实验-5天计划.md   真实硬件闭环（早期计划，已被正式方案取代）
docs/第一触发-实验设计.md  候选 v2：从自身运动学“我/世界”边界
docs/模拟实验-5天计划.md   仿真 fallback：DINOv2+预测+主动探索
docs/手指指认与教室方案.md  手指→桌面平面→“那里”（T1 暂停）
docs/课程项目-主张.md     课程一句话主张：学习的“那里”
docs/Claire-视频分镜与提示词.md  完全体视频分镜/提示词（形态待定）
docs/认知实验设计.md     具身对象恒存 EOPA：假设、条件、测量
docs/最终效果.md         现场效果、四态归因与书豪要做的事
docs/项目叙事.md         从完整体 Claire 到她的第一种感官
docs/相关工作与创新.md    论文/产品对照与可选的创新层级
docs/模型分工.md          DeepSeek / Claude / Kimi 的任务路由
docs/协作工作流.md        三模型任务卡、交接与前端流水线
docs/报告与展示.md      11/12 报告叙事与答辩
PLAN.md                本期唯一方案
STATE.md               真实进度
Claire-采购清单.md      最小硬件清单、采购与装配
```

旧方案（外壳、固定相机、预测、手部、多目标、旧固件）已移出工作区，归档在 `D:/Dev/maybe-useful/_archive/recognition-legacy-2026-11-02/`，不在当前链路。

## 后续与报告

- [FUTURE.md](FUTURE.md)：每个后续功能对应的失败证据与 Stark 长线路线（RSI 不在本课程）。
- [docs/报告与展示.md](docs/报告与展示.md)：60 秒脚本、论文锚点、项目路径、资金用途与预期提问。

`organ.py`、`body_webcam.py`、`core/`、旧固件和旧采购清单属于历史探索，不在当前交付链路上。
