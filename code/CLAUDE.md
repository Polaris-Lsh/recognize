# Claude Code 项目规则：Claire

> 项目只做一件事：不靠标签，只靠自己转、自己看，系统能不能从经验里长出一点对世界的理解。
> 架构、模型、Viewer 由 Claude 自行设计；先读需求简报，不要照搬旧架构草案。

先读：

- `README.md`
- `docs/05-Claude-任务简报.md`
- `docs/00-项目现状与要求.md`
- `docs/01-实验方案与日志.md`
- `docs/04-论文与文献.md`

## 当前范围

- 代码在 `code/`；数据在 `data/`；硬件在 `hardware/`。
- 当前数据：`data/experiments/`（夜间 125 chunk / 10,010 帧）。
- 旧 pilot：`data/results/night_pilot/`（A 成立、B 不支持），可作 baseline，不是最终结论。
- 不加载 CLIP / DINO / ImageNet / 检测器 / 语言模型；不做人类标签监督。
- 时间/地点先不输入模型，只记录用于分析。
- 架构/损失/Viewer/在线更新由 Claude 决定，但必须满足 `docs/05-Claude-任务简报.md` 的能力与验收。

## 工作流

1. 先写设计说明：为什么这么分层、怎么保证场景结构不被动作目标吞掉。
2. 小步实现；先跑通 smoke，再扩。
3. 每次实验记录配置、数据、指标、失败样本。
4. 高风险改动标 `NEED_GPT_REVIEW`；不直接改 `main`。
5. 交接写 `docs/handoffs/<task>.md`（可新建目录）。

## 命令

```bash
cd D:/Dev/maybe-useful/recognition
export PYTHONPATH=code
.venv/Scripts/python.exe -B -m experiments.collect_session --help
.venv/Scripts/python.exe -B -m experiments.overnight_collect --help
```

## 文件边界

- 可改：`code/`、`data/results/`（新结果）。
- 共享/只读：`docs/00-...` 到 `docs/04-...`；`data/experiments/` 原始数据不改。
- 不碰：`.git/`、`.workbuddy/`、`data/experiments/` 原始帧。
- 不删除失败 run；失败样本保留。

## 写作

用户叫书豪。中文回答，先结论和风险；不要用“主人/同伴/用户”称呼他。
