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
  life.py             生命运行时 v0（持续闭环+内在驱力）
  analysis_abc.py     A/B/C 描述子分析（主结果）
  machine_v1.py       统一机器 v1（惊讶核心 + 失败检测记录）
  evidence_v2.py      证据原语 v2（F19 失败留档）
  loop1_*.py          环1 各步实验
  stage2*.py          第二阶段时序模型与电池
  train.py / evaluate.py / audit_run.py / collect_episode.py / viewer.py
  devices/ models/ experiments/  支撑包

data/
  experiments/        当前有效数据（A*/B*/C*）+ 第一阶段 125×train_random + e21_*
  life/               生命运行时真实会话（空，待跑）
  results/            结果：E2.1（第二阶段全部指标/图）、T6（第一阶段）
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

# 生命运行时（真实会话前先冒烟）
.venv\Scripts\python.exe code\life.py --steps 20 --run-id life_001
```

## 纪律

预注册 → 采数 → 双关卡验证（验证器+描述子）→ 分析 → 失败全归因。
架构每个构件必须由一次涌现结果"挣"来；不手调阈值造机制；不上语义；不镀金。
