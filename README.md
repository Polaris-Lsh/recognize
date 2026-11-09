# Claire：从自身动作经验里长出视觉理解

> **唯一任务：不靠标签，只靠自己转、自己看，系统能不能从经验里长出一点对世界的理解。**
> 不追赶已有机器视觉训练；从真实感觉–动作经验开始，按人类早期视觉的形成顺序做可证伪的小实验。

## 目录

```text
code/         代码（实验台/运行时/分析/模型）
data/         实验数据与结果（experiments/ life/ results/ _archive/）
docs/         00–17 文档 + 3 个 HTML 原理页（+ handoffs/）
hardware/     STEP / STL / 3MF
WORKSPACE.md  工作区地图与常用命令（先读这个）
README.md     本页
```

`.venv/`、`.git/`、`.workbuddy/` 是运行环境/项目元数据，不占项目内容。

## 最新状态（2026-11-09）

- 主线：**主动因果飞轮**——生命运行时 v1 已从 EMA 像素惊讶升级为在线动作世界模型；双预测头在行动前的分歧驱动转头，无标签、无外部奖励。
- 独立回放段：真实动作 MSE 0.070 / 零动作 0.104 / 交换动作 0.119（79 次转移），动作确实进入视觉后果预测。
- 真实桌面公共 probe（59 次转移，模型均不训练）：两对好奇/随机 MSE 为 0.180/0.226、0.146/0.206；好奇平均低 24.5%。这是两对 pilot，不是统计显著或物体理解证明。
- 限制：同一桌面、画面中有人运动；双头共享部分网络，分歧不是校准不确定性。原始在线误差受视角难度影响，只以公共 probe 比较模型。
- 已有资产：描述子 A 0.81 / C 0.73 / B 0.57（LOO）；神谕段界惊讶 B 0.428 > C 0.274 ≈ A 0.186；证据门控阈值路线已判死。
- 当前有效数据：A1–A14 / B1–B16 / C1–C4 + e21 系列 + LifeV1 真实会话/probe；失效/冒烟已归档到 `data/_archive/`。

## 当前状态（2026-11-08，历史）

- 硬件：MF200 + 2× MG90S + ESP32-S3；相机 App 关闭后 MSMF 正常。
- 夜间数据：**10,010 帧 / 125 chunk**（wardrobe，01:00–06:00，单地点/单时段）。
- 同场景 test（wardrobe）：True 0.0219 vs Zero 0.0645，A 成立。
- 数据审计（action 与帧差相关）：wardrobe 0.747 可用；desk −0.144、bed −0.016 **不可用于 A**。
- 因此 desk/bed 的“A 失败”不是模型结论：动作标签没有解释画面变化（手持/装配/机位问题）。
- **唯一有效的 A 证据**：wardrobe 同场景 test，True 0.0219 vs Zero 0.0645。
- B/分组**不支持**：mask 接近均匀；不能叫 Slot Attention/segmentation。
- 结论：跨位置结论暂不能下；先把 action 测量做对。

## 实验台与说明书

- `code/bench.py`：手动实验台——你决定何时转头/遮挡/移物，事件手动标记，输出兼容分析管线；
- `docs/14-实验说明书.md`：从零讲清每个变量、每次操作、每份数据、每个统计量。

**v3**：一个会话连跑多个 run；`Shift+S` 随时保存（终端输入 run-id，存完继续）；时间完全自由（1/2/3/4 标记事件时刻）；`P` 暂停。数据关卡：`code/validate_run.py`——PASS 才进分析（已定量抓出旧 violation 操纵不足 F2）。

运行（终端里执行，窗口内按键操作）：

```powershell
$env:PYTHONPATH="code"
.venv\Scripts\python.exe code\bench.py --run-id my_exp_001 --place shelf --object pen
```

## 第二阶段 E2.1（2026-11-08 晚）

- 平衡数据：self / external / occlusion / handheld 各 300 帧（条件带相位标注）。
- 模型：短序列 GRU 潜空间 + 重建从 z 走；occlusion 为 held-out 条件。
- 结果：70 帧遮挡中状态不崩（0.038→0.049，解除后回落 0.041）；
  但 **EMA(0.5) 比学到的 GRU 更稳（0.032 vs 0.049）**——不能把"记忆"与"低通滤波"区分开。
- **最终判决（4 对重复，自然版违反预期）**：物体恒存/预期违反为**干净负结果**；真遮挡状态保持优于平滑对照（成立）；经历组织成立（6 episode 超随机 3 倍）。详见 `docs/12-E2.1能力卡.md`、`docs/13-第二阶段实验记录.md`。
- 架构 + Viewer 交给 Claude；本仓库只保留需求简报，不预写实现。

## 快速开始

代码在 `code/`，运行时需要 `PYTHONPATH=code`：

```powershell
cd D:\Dev\maybe-useful\recognition
$env:PYTHONPATH="code"

# 10 步 smoke（相机 App 必须关闭）
.\.venv\Scripts\python.exe -m experiments.collect_session `
  --port COM4 --camera 1 --backend msmf --steps 10 `
  --split val --strategy random --max-step 12 `
  --run-id smoke_04 --place desk --note "natural light"

# 一个场景 100–200 步（换 --place 重复）
.\.venv\Scripts\python.exe -m experiments.collect_session `
  --port COM4 --camera 1 --backend msmf --steps 150 `
  --split train --strategy random --max-step 12 `
  --run-id train_desk_day --place desk --note "daylight"

# 过夜长跑（80 步一 chunk，冷却 60s，5 小时）
.\.venv\Scripts\python.exe -m experiments.overnight_collect `
  --hours 5 --chunk-steps 80 --cooldown 60 `
  --strategy random --max-step 12 --place desk --scene desk `
  --note "night_quiet" --port COM4 --camera 1 --backend msmf --min-free-gb 20
```

数据：`data/experiments/<run_id>/`；pilot 结果：`data/results/night_pilot/`。

## VSCode

**只选项目解释器**：

```text
D://Dev//maybe-useful//recognition//.venv//Scripts//python.exe
```

不要选 Python 3.14 全局、uv 缓存或 conda base；那些都没有 torch。  
`.vscode/settings.json` 已固定解释器、`PYTHONPATH=code`、Pylance 路径；`launch.json` 有：

- `Claire: Live Viewer`（实时相机）
- `Claire: Replay Viewer`（回放一段数据）

F5 选对应配置即可。运行前关闭 Windows Camera App，否则相机被独占。

## 文档

| 文件 | 作用 |
|---|---|
| `docs/00-项目现状与要求.md` | 计划、状态、长期要求/问题 |
| `docs/01-实验方案与日志.md` | 自然多场景协议、实验日志、发展映射 |
| `docs/02-实验手册.md` | 每阶段讲解、自动化、失败分析 |
| `docs/03-报告与演示.md` | 报告叙事、现场互动、备用视频 |
| `docs/04-论文与文献.md` | 论文骨架、文献地图 |
| `docs/05-Claude-任务简报.md` | 给 Claude 的背景/需求/约束（不指定架构） |
| `docs/06-Claude架构设计.md` | Claude 初稿（有审查修正横幅） |
| `docs/07-修正方案.md` | pred/recon/action/mask 解释 + 时序修正 + 下一步 |
| `hardware/README.md` | 硬件清单 + X1C 打印参数 |

## 边界

- 多场景自然数据、二轴、从零训练；不加载 CLIP/DINO/ImageNet/检测器。
- 不声称意识、通用理解、通用跨场景泛化；只报留出场景 pilot 的成立/失败。
- 失败结果保留；先排除平凡解/对齐/泄漏，再改模型。
- 成功不必须是正面：干净的否定同样是结果。
