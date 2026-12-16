# Claire —— 从自身动作经验里长出视觉理解

[English](README.md) · [价值总账](docs/20-价值总账.md)

> 一个最小具身视觉实验：给摄像头装上能转的两轴云台，只靠自己的动作和原始像素学习——没有标签，没有预训练视觉模型。
> 研究冲刺期 2026-11-07 → 11-10（三天），之后作为原型封存。

**问题**：不靠标签，只靠自己转头、自己看，一个空白的视觉系统能不能从经验里长出一点对世界的理解？

**核心发现——知道 ≠ 预期。**
系统能编码"发生了什么"（笔回来 vs 笔没了：从循环状态留一 run 解码准确率 0.79），但笔消失时它并不"惊讶"（揭幕反应 1.024 vs 1.575，3 对重复，负结果）。预测不是预期；稳定只停在"场景惯性"，没到物体恒存。

全项目严格提炼——每条结论的数字与文件出处、边界、死路、可复用资产、下一步——见 **[docs/20-价值总账.md](docs/20-价值总账.md)**。

## 经复查站得住的结论

| # | 结论 | 关键数字 | 边界 |
|---|---|---|---|
| 1 | 动作条件预测（A）**只在动作测准的数据上成立** | T6 test_same（1185 对）：True .0216 < Zero .0651 < Shuffle .0897 < Copy .1822；衣柜 corr(动作, 帧差) .747；desk −.144、bed −.016 → 测量失败 | 单场景、单 seed、像素 MSE |
| 2 | **物体身份描述子**从"消失 ↔ 重现"免费长出来（零标签，iSEE/Gibson 原则） | held-out 笔回来 **.754** vs violation 均值 **−.239**（4/4 分离） | 小样本；见下方注意 |
| 3 | 状态编码事件结局，**但不会预期** | 留一 run 解码 h .79 vs 单帧 z .50 vs 位姿 .27；揭幕反应 violation 1.024 vs consistent 1.575（−.55，3 对） | 干净负结果 |
| 4 | 70 帧遮挡的保持：**场景惯性，不是物体恒存** | GRU .00127 < EMA(0.5) .00251（离遮挡前状态近 2×），解除后回到 .00181 | 合成版与自然版违反预期均为 null |
| 5 | **灾难性遗忘真实存在，replay 能防住** | naive desk .146 → .237 vs replay（留 64 条旧经验）.142；衣柜 .199 → .055 | — |
| 6 | **驱力决定迁移**（pilot） | 冻结公共 probe（59 条真实转移）：curiosity .180/.146 vs random .226/.206（true<zero 2/2 vs 0/2），每臂 n=2；静态三驱力 probe：coverage .257 < curiosity .275 < random .403，但 copy .238 更低 | pilot；"胜随机"，不是"胜 copy" |
| 7 | **学习型因果证据门控（M1）** | 段界 22/26；惊讶 B .489 > A .421 ≈ C .285；`M1_passed=false` | 阈值启发式 4 连败；门控未闭合 |
| 8 | **真实回看闭环**：机械成立，感知不成立 | A15/B17 均完成 8.63° → 20.63° → 8.63°；身份相似度 B17 .983 ≈ A15 .975 | 不算恒存证据 |

死路也留档：阈值式遮挡检测（4 连败）、残差动作模型、progress 驱力、违反预期、slots/mask 分组、自我/世界运动区分——见总账 §3。

## 仓库结构

```text
code/        Python（PYTHONPATH=code 扁平导入）+ 固件 + 设备工具
  bench.py / bench_config.json   手动实验台 v5（引导协议、--relook）
  validate_run.py / audit_run.py 数据关卡（S1–S3）与 action–framediff 审计
  analysis_abc.py / loop1_descriptor.py   A/B/C 描述子 + 重现自监督描述子
  life.py / evaluate_life.py / replay_head.py   在线世界模型运行时 + 冻结 probe 评估
  m1_gate*.py / relook.py / analyze_relook.py   学习型因果门控 + 回看
  train.py / evaluate.py / viewer.py / models/sacp.py   第一阶段动作条件预测器（T6）
  stage2*.py / loop1_*.py / machine_v1.py / evidence_v2.py   阶段实验（含死路）
  models/online_world.py   LifeV1 在线世界模型
  experiments/ · devices/ · firmware/claire_head/claire_head.ino
docs/        实验记录、能力卡、失败台账与价值总账
  report/      10 分钟报告（HTML、notes、PDF）
  explainers/  三个原理页（story / conditions / flywheel）
hardware/    Head_original.step · part2.STL · part2_flip.3mf · 打印指南（README.md）
data/        不完全进 git：experiments/、life/（原始帧、权重）只留本地；
             results/（JSON + 图 = 每条结论的凭证）入库
```

## 快速开始（Windows / PowerShell）

```powershell
cd <repo> ; $env:PYTHONPATH="code"     # 需有装好 code/requirements.txt 的 .venv

# 1) 手动实验台（先关掉 Windows Camera App；MSMF 后端）
.venv\Scripts\python.exe code\bench.py --config code\bench_config.json

# 2) 数据关卡 —— PASS 才允许进入分析
.venv\Scripts\python.exe code\validate_run.py A5 B16 C2

# 3) A/B/C 描述子分析
.venv\Scripts\python.exe code\analysis_abc.py

# 4) 在线世界模型运行时（默认驱动 coverage）+ 冻结公共 probe 评估
.venv\Scripts\python.exe code\life.py --steps 80 --drive coverage --run-id life_new
.venv\Scripts\python.exe code\evaluate_life.py --run data\experiments\probe_world_001 `
    --models life_v1_curiosity_001 life_v1_random_001
```

第 1、4 条需要相机/云台（COM 口、MF200）以及不在 git 里的 `data/` 原始数据。

## 状态与边界

- **小样本 pilot**：LifeV1 每臂 n=2（效应 0.004–0.013）；主张是"方向性必要条件"，不是规模律。
- **一笔需修的可复现性欠账**：被引用最多的描述子三数（A .814 / C .726 / B .572 及其 oracle 惊讶）没有结果文件支撑。用修正后的测试集重跑仓库脚本得 A .362 / C .649 / B .477（预注册预测**不成立**，测试集含 9 个被判污染的 WARN A 轮）；只在 4 个干净 A 轮上做留一交叉得 A .755 / C .695 / B .564，折间方差很大。在口径统一并重跑之前，只引 4/4 分离（结论 2），不要引三数。详见 [docs/20-价值总账.md](docs/20-价值总账.md) §1。
- 不声称意识、通用理解或跨场景泛化。
- 硬件：ESP32-S3 + 2× MG90S（pan/tilt）+ MF200 UVC 相机；见 `hardware/README.md`。
