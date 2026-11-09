# 工作区地图（2026-11-09 整理后）

> 根目录只保留：`README.md`、`WORKSPACE.md`、`bench-start.bat`、`code/`、`data/`、`docs/`、`hardware/`。
> `.venv/`、`.git/`、`.vscode/`、`.workbuddy/` 是环境/元数据，不属于项目内容。

## 一句话

让一个空白的具身视觉系统（Claire）自己转头、自己看，从经验里长出对世界的理解。
当前主线：**从预测到预期**——长出"东西不会凭空消失"这个信念，并用惊讶证明它。

## 目录

```text
code/                 运行代码（扁平导入，勿改路径）
  bench.py            实验台 v4（引导式；R/Tab/Shift+S/N×2/O）
  validate_run.py     数据关卡（S1结构/S2遮挡真实/S3操纵正确）
  life.py             生命运行时 v1（在线动作世界模型+分歧好奇）
  evaluate_life.py    公共 probe 冻结评估（true/zero/shuffled/copy）
  analysis_abc.py     A/B/C 描述子分析（主结果）
  machine_v1.py       统一机器 v1（惊讶核心 + 失败检测记录）
  evidence_v2.py      证据原语 v2（F19 失败留档）
  loop1_*.py          环1 各步实验
  stage2*.py          第二阶段时序模型与电池
  train.py / evaluate.py / audit_run.py / collect_episode.py / viewer.py
  devices/ models/ experiments/  支撑包（models/online_world.py=LifeV1 模型）

data/
  experiments/        当前有效数据（A*/B*/C*）+ 第一阶段 125×train_random + e21_* + probe_world_001
  life/               LifeV1 真实会话、回放、stream.csv、latest.jpg、model.pt
  results/            结果：E2.1、T6、LifeV1（公共 probe 对比）
    _debug/           一次性调试图
  _archive/           失效/冒烟数据（invalid_runs/ life_smoke/）

docs/                 00–17 主文档 + 3 个 HTML 原理页
docs/handoffs/        历史交接（含旧 CLAUDE 规则）
hardware/             STEP / STL / 3MF
```

## 当前有效数据（勿动）

- **A1–A14 / B1–B16 / C1–C4**：A/B/C 协议（C 为手部动作对照）
- **e21_self_002 / e21_external_001 / e21_handheld_001**：第二阶段训练集
- **e21_external_002 / e21b_consistent_002–004 / e21b_violation_001–003**：held-out 测试
- 无效/冒烟 run 已移入 `data/_archive/invalid_runs/`，不再参与分析

## 关键结果（点进去看）

- 能力卡：`docs/12-E2.1能力卡.md`
- 实验记录：`docs/13-第二阶段实验记录.md`
- 失败台账：`docs/16-失败归因台账.md`（F1–F19 全量）
- 方向标定：`docs/17-方向标定.md`
- 原理页：`docs/explainer_story.html` / `explainer_conditions.html` / `explainer_flywheel.html`
- 主结果图：`data/results/E2.1/scoreboard_oracle.png`、`evidence_v2_scoreboard.png`
- **LifeV1 成果与故事：`docs/18-成果与故事.md`**（好奇心 vs 随机：探针 2/2 vs 0/2）
- LifeV1 数据：`data/life/life_v1_{curiosity,random}_{001,002}/`、探针 `data/experiments/probe_world_001/`、复核 `data/results/LifeV1/recheck.json`
- LifeV1 公共 probe：`data/results/LifeV1/probe_world_001_repeated.json`（两对好奇/随机）

## 常用命令

在项目根目录的终端里：

```text
$env:PYTHONPATH="code"

# 实验台（推荐：桌面 Claire实验台.bat）
.venv\Scripts\python.exe code\bench.py --protocol A --place desk --object pen

# 数据关卡（PASS 才分析）
.venv\Scripts\python.exe code\validate_run.py A5 B16 C2

# A/B/C 主分析
.venv\Scripts\python.exe code\analysis_abc.py

# 生命运行时 v1（真实会话前先冒烟；random 为对照）
.venv\Scripts\python.exe code\life.py --steps 80 --drive curiosity --run-id life_new

# 在公共 probe 上冻结比较，不更新模型
.venv\Scripts\python.exe code\evaluate_life.py --run data\experiments\probe_world_001 --models life_v1_curiosity_001 life_v1_random_001
```

## 纪律

预注册 → 采数 → 双关卡验证（验证器+描述子）→ 分析 → 失败全归因。
架构每个构件必须由一次涌现结果"挣"来；不手调阈值造机制；不上语义；不镀金。
