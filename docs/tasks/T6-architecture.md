# Task T6：架构 v2（场景表征 + 动力学 + Viewer）

Owner: Claude（实现）
Planner: DeepSeek
Reviewer: GPT / Codex
Stage: architecture
Branch: impl/t6-architecture
Depends on: `docs/架构-v2.md`、`experiments/collect_session.py`、夜间数据

## 目标

搭一个**最小可扩展**的闭环骨架，不追求“完美大模型”：

- 场景表征（重建/attention）与动作动力学分开；
- True/None/Shuffle + copy/mean/static 基线；
- 实时 Viewer：真实画面 + 重建 + 预测 + 误差热图 + attention；
- 在线更新接口（先实现 periodic，不默认开）。

## 交付

1. `claire/perception.py`
   - `Encoder` / `Decoder` / `attention_map()`；
   - 输入 64×64 或 96×96；输出 latent。
2. `claire/dynamics.py`
   - `D(z_t, action) -> z_{t+1}`；
   - 支持 None/Shuffle 条件。
3. `claire/losses.py`
   - recon / pred / latent / contrastive；λ 可配置。
4. `experiments/train_v2.py`
   - 多 run/scene 读取；按 run 划分；
   - 3 seeds 可选；
   - 保存 config/metrics/checkpoints。
5. `experiments/evaluate_v2.py`
   - copy/mean/static baseline；
   - action shift ±1/±2 帧；
   - 同场景/留出场景分开；
   - latent std / probe。
6. `claire/viewer.py` + `experiments/visualize_live.py`
   - OpenCV 四格 + HUD；
   - 可选 FastAPI MJPEG/WebSocket；
   - 只读模型，不训练。
7. `claire/online.py`
   - replay buffer + 每 N 帧小更新 + anchor 评估 + 回滚；
   - 默认关闭。
8. `tests/test_architecture_v2.py`
   - 形状、forward、checkpoint、viewer 数据契约、copy baseline。

## 验收

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.train_v2 --smoke
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.evaluate_v2 --run results/latest
PYTHONPATH=. "$CLAIRE_PY" -B -m experiments.visualize_live --model results/latest --camera 1
```

必须：

- copy baseline 报出；
- action shift 曲线峰值在 0；
- run/scene 不泄漏；
- viewer 延迟 <200ms；
- 失败 run 保留。

## 边界

- 不做 CLIP/DINO/ImageNet 预训练；
- 不做完整世界模型/RL；
- 不把 attention 叫 semantic segmentation；
- 不在 Viewer 里训练；
- 不替书豪定验收阈值。

## 交接

Claude 完成 → `docs/handoffs/T6.md`（命令/结果/延迟）→ GPT 审固定 SHA → DeepSeek 整合。
