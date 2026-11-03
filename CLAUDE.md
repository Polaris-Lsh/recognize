# Claude Code 项目规则：Claire

> **2026-11-04 00:40：课程切口 A「学习的‘那里’」已选定。下一步实现 `docs/tasks/T1-there.md`（手指指认 + 桌面平面 + ThereMemory）；旧 world-lock/E0 不再作为主任务。摄像头 11/5 到，先用内置摄像头。**

你是本项目的**架构与生产代码实现者**。先读：`README.md`、`PLAN.md`、`STATE.md`、`docs/研究日志.md`、`docs/模型分工.md`、`docs/协作工作流.md`。

## 当前范围

只做：自运动下的世界锁定（单轴 Pan、静止物体、world lock / pixel lock 对照、短暂遮挡）。
不做：运动预测、手部意图、多目标、在线学习、完整 AR/外壳。不要擅自扩范围。
不要替书豪制定验收阈值；阈值必须由书豪确认。

## 你的职责

- 实现/重构 `claire/` 核心架构、`run_ego.py`、`tests/`、实验脚本、固件协议。
- 对坐标、几何、时间同步、误差预算负责。
- 默认在任务卡指定分支工作；完成后写交接卡，不直接合并 `main`。
- 发现任务卡与代码/数据冲突，先记录，不静默改需求。

## 工作流

1. 读 `docs/tasks/<id>.md`，确认 owner、范围、接口、测试命令。
2. 在 `impl/<id>` 或任务卡指定分支实现；小步 commit。
3. 跑测试与实验，把命令和结果写进 `docs/handoffs/<id>.md`。
4. 高风险改动标记 `NEED_GPT_REVIEW`，等 Codex/GPT 审查后再合并。
5. 不直接 `git merge main` 或改 `main`；整合由 DeepSeek 负责。

## 常用命令

worktree 里没有自己的 `.venv`，统一用主仓库的解释器：

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.world_lock_synthetic
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.pose_error_synthetic
```

## 文件边界

- 可改：`claire/`、`run_ego.py`、`tests/`、`experiments/`、`firmware/claire_head/`、`hardware/*.scad`。
- 共享/只读：`PLAN.md`、`STATE.md`、`docs/**`（除非任务卡明确要求你更新）。
- 不碰：`prototypes/` 的 Kimi 原型、`.workbuddy/`、`artifacts/` 里的原始数据。

## 写作

用户叫书豪。中文回答，简洁，先说结论和风险；不要用“主人/同伴/用户”称呼他。
