# T6 实现审查（当前工作树）

> Reviewer: DeepSeek
> Date: 2026-11-08
> Scope: `code/models/sacp.py`、`code/train.py`、`code/viewer.py`、docs/06、docs/handoffs/T6.md
> Verdict: **PASS WITH FIXES / 不建议按当前状态验收**

## 0. 相比旧 pilot 改了什么

| 维度 | 旧 pilot | 新 T6 | 评价 |
|---|---|---|---|
| 目标 | 单任务 next-frame | 多任务 pred + recon + action + mask | 方向对 |
| 表征 | 全局 latent | 全局 z + 线性 slots + masks | 概念对，实现不够 |
| 动作 | decoder 注入 | action head 从 slots 预测 | 目标可，但语义需定义 |
| 数据 | 100/25 run split | 109/20 run split | 无 test，仍是单场景 |
| 可视化 | 无 | HUD + 预测/掩码 | UI 有想法，但指标语义错 |
| 交付 | 脚本 | 文档/模型/样本 | 文档与代码不一致 |

## 1. 阻断级问题（必须先修）

### P0-1 `code/models/sacp.py` 被 git 忽略

- `.gitignore:55` 的 `models/` 匹配了 `code/models/sacp.py`。
- `git check-ignore -v code/models/sacp.py` 已确认。
- 后果：提交/克隆后模型代码缺失，Viewer/train 直接 import 失败。
- 修：改成 `/models/`（只忽略根目录旧模型），或加 `!code/models/sacp.py`；确认 `git ls-files code/models/sacp.py` 有输出。

### P0-2 没有 test set，也没有跨场景评估

- `train.py:101` 只 glob `train_random_*`；`load_train_val_split` 只有 train/val（85/15）。
- `docs/06` 声称 100/15/10 test；`docs/handoffs/T6.md` 声称 109/20；代码里没有 test。
- 所有指标来自同一夜间场景的 20 个 val run，不能支撑“跨场景/泛化”。
- 修：固定 `data/splits.json`（train/val/test by run + scene），test 只评估；先做同场景 test，再谈留出场景。

### P0-3 文档声称的 True/None/Shuffle/copy/mean 基线，代码没有实现

- `eval_epoch` 只跑真实 action（`train.py:142`），没有 zero/shuffle/copy/mean。
- `docs/06` 4.2、`handoffs/T6.md` 第 9 节却写了这些对比。
- 我手工补测 val（109/20 split，best checkpoint）：
  ```text
  pred 0.0218
  zero 0.0588
  shuffle 0.0841
  copy 0.1820
  ```
  A 在 val 上成立，但这不是代码交付的评估，不能写进“已完成”。
- 修：把四个基线写进 `eval_epoch`/独立脚本，输出 CI/每 run 结果。

### P0-4 “Slot Attention”不是 Slot Attention

- `sacp.py:41` 是 `Linear(z_dim -> K*32)`，没有 iterative attention、没有 slot 竞争、没有 slot 到 decoder 的路径。
- `masks` 由 `mask_gen(z)` 单独生成（`sacp.py:76`、`115`），**没有参与** `x_pred` / `x_recon` 的生成。
- `slots` 只喂给 `action_head`（`104-105`），不参与预测/重建。
- 所以文档里的 “z_slots_action”“Slot Spatial Decoder”“slots 捕捉物体” 与实现不符。
- 修：要么实现真正的 Slot Attention（slot attention + slot decoder + mask 参与重建），要么改名为 `linear slots / attention maps`，不要叫 object-centric。

### P0-5 `loss_mask_reg` 恒等于 0，mask 学不到分组

- `train.py:126-127`：
  ```python
  mask_sum = out.masks.sum(dim=1)  # 每像素 4 个 slot 和为 1（softmax）
  loss_mask_reg = (mask_sum - 1.0).abs().mean()
  ```
- 实测 `mask_reg ≈ 1.5e-8`；mask 空间 std ≈ 0.021，基本均匀。
- 没有空间连贯性、熵、slot 差异约束；mask 只是可视化装饰。
- 修：用 per-pixel slot entropy + 空间 TV/边缘一致性 + slot 重建损失；mask 必须参与 `x_recon` 或 slot decoder，否则无法证明分组。

### P0-6 Viewer 的动作语义错位

- `viewer.py:211`：`dpan = status.pan - prev_action[0]`，这是**上一帧到当前帧**的动作；
- 模型训练时 `(x_t, action_t) -> x_{t+1}`，`action_t` 是**当前帧之后**的动作；
- Viewer 却把“刚发生的动作”喂给“预测下一帧”的模型，并拿它和 `a_pred` 比较。
- 第一帧 `prev_action=[0,0]`，`dpan` 直接等于当前绝对角，首帧巨大。
- 修：明确动作语义：要么用 `(prev_frame, prev_action) -> current`，要么用“目标角/下一动作”作为 `action_t`；首帧跳过；记录时间戳对齐。

### P0-7 置信度指标语义错误

- `viewer.py:286`：`pred_mse = MSE(x_pred, frame_small)`，把“预测下一帧”和“当前帧”比较。
- 结果是“画面动了多少”，不是“预测准不准”；镜头一转，置信度就掉。
- 修：缓存上一帧的 prediction，在当前帧到达后与真实当前帧比较；或用延迟 1 帧的 prediction-actual MSE；HUD 显示“lagged MSE”。

### P0-8 缺失文件/命令断裂

- `docs/06` 引用 `viewer_realtime.py`、`visualize_results.py`、`data/splits.json`；这些文件不存在。
- `docs/handoffs/T6.md` 的 `visualize_results.py` 命令会失败。
- `.vscode/launch.json` 仍指向 `code/live_viewer.py` 和 `code/viewer_realtime.py`；当前只有 `code/viewer.py`。
- `viewer.py` docstring 也写的是 `code/live_viewer.py`。
- 修：统一入口为 `code/viewer.py`；补 replay 模式或删 launch；修复文档命令；`visualize_results` 要么恢复，要么删文档引用。

## 2. 重要问题（高优先）

### P1-1 新采集的 T6 数据没进训练

- `train.py:101` 只匹配 `train_random_*`；`train_T6_desk_001`、`smoke_T6_001` 不在其中。
- 所以 handoff 的 “270 帧新采集” 与实际训练数据（旧夜间 109/20 runs）不一致；指标不是新数据的。
- 修：把新数据加入 split，或明确写“T6 指标仍来自旧夜间数据”；不要混着讲。

### P1-2 动作头不是“动作表征探针”

- `a_pred = action_head(slots)`，而 slots 来自当前帧；target 是当前帧之后的 Δ 动作。
- 它可以从画面/姿态推断动作，但没有 zero/shuffle 对照；`r2_action` 在 `eval_epoch` 里固定 0.0（`train.py:149`），从未计算。
- 实测 action RMSE ≈ 2.20°/2.01°，不等于“slots 保留了动作信息”。
- 修：定义清楚是“从当前帧预测下一动作”还是“动作条件表征”；加 zero/shuffle action 头对照；用 Ridge probe + 跨 run 评估。

### P1-3 结果数字口径混乱

- 训练 MSE 是 `[-1,1]` 归一化（0.0217），可视化 `pred_mse` 是 0–255（4987），两者不可比。
- handoff 把 “0.0217 vs 旧 0.0111” 写成“改进”，但 0.0217 更差；split/数据也不同，不能直接比。
- handoff 说 “action RMSE 2.1/1.8”，实测 2.20/2.01；文档应给可复现命令。
- 修：统一报告口径（normalized MSE + 0–255 MSE 分列），标注 split/数据版本；不要用“改进”除非同 split 同指标。

### P1-4 数据/隐私

- `data/results/T6/visualizations/sample_000.png` 输入里有人脸/人物；若来自 T6 采集，报告/展示会泄露隐私，也会让模型学人。
- 修：筛掉含人/床的帧；或在采集时避开；报告用无隐私样本；记录 scene/note。

### P1-5 训练/评估缺少可复现性

- `load_train_val_split` 用 `random.shuffle`，只有全局 seed；没有保存 split。
- `docs/06` 声称 `data/splits.json`，实际没有。
- `smoke_test` 取 `smoke_*` 的第一个（可能是旧的 10 帧 `smoke_01`），不是 `smoke_T6_001`。
- 修：生成并提交 `data/splits.json`；保存 config/seed/git hash；smoke 明确指定 run_id。

## 3. 建议的修复顺序

1. **P0-1** 取消 `code/models` 的 ignore，确认代码进 git。
2. **P0-2/P1-1** 固定 split（train/val/test + scene），把 T6 新数据纳入或明确不用。
3. **P0-3** 实现 zero/shuffle/copy/mean 基线；先跑同场景 test。
4. **P0-4/P0-5** 要么实现真 slot attention + mask 参与重建，要么改名并删掉“object-centric”叙事；修 mask loss。
5. **P0-6/P0-7** 修 Viewer 动作时序与 lagged MSE；首帧跳过。
6. **P0-8** 统一入口/命令；修 launch/docs。
7. **P1-2** 动作头加对照，明确它测什么。
8. 最后再谈跨场景/时间；现在没有证据。

## 4. 结论

- 方向：多任务 + 场景重建 + 可视化，是对的。
- 现状：**A 在 val 上仍成立（真动作优于 zero/shuffle/copy）**，但这是 reviewer 手工补测，不是交付代码的结果。
- B/分组：**没有成立**；mask 基本均匀，slot 不是 attention。
- 不建议把当前版本写成“已验证 Slot Attention / 跨场景 / 完整基线”；先修 P0，再谈论文结论。

---

## 5. 2026-11-08 修正后复测（重要）

发现并修复了训练配对的动作时序错误：

- 采集 CSV 的 `dpan/dtilt` 是“上一帧 → 当前帧”的动作；
- `train.py` 旧代码把 `row_t` 的动作配给 `(x_t, x_{t+1})`，动作整体错位一帧；
- 已改为使用 `row_t1` 的动作。

### 旧 checkpoint（错位训练）

```text
true 0.0763
zero 0.0579   ← 动作反而更差，说明 A 被错位污染
```

### 修正后重训

- 110 train runs / 20 val runs；8,453 / 1,750 pairs；
- val：True 0.0547 vs Zero 0.0895（−38.8%）；Shuffle 0.1193；Copy 0.1813；Mean 0.2424；
- action RMSE：dpan 2.89° / dtilt 3.07°；
- mask 空间 std ≈ 0.017，mask_reg ≈ 1.5e-8，仍然接近均匀。

**结论**：A 在 val 上成立，但这是修正时序后的新结果；旧 checkpoint 与旧数字全部作废。B/分组仍不支持。

---

## 6. 正式 test 结果（2026-11-08）

- split：94 train / 20 val / 15 test_same / 1 test_cross(desk)；
- test_cross desk 完全不参与训练。
- 同场景 test：True 0.0216 vs Zero 0.0651（−67%），A 成立；
- 跨位置 test：True 0.2639 vs Zero 0.2304，Copy 0.1754，A 失败；
- 结论：动作条件预测是位置特定的；不能声称跨位置泛化。

---

## 7. 同位置新视角 test（2026-11-08 18:10）

- 采集 `test_same_desk_002`（完整书桌，camera fixed）与 `train_desk_fixed_001`（另一 run，训练）；
- 测试 run 不训练。
- 加同桌 train 前：True 0.2374 / Zero 0.2364 / Copy 0.0288；
- 加同桌 train 后：True 0.0565 / Zero 0.0561 / Copy 0.0288；
- 结论：视角覆盖显著缩小误差（0.237→0.056），但模型仍不如 copy；同位置新视角 A 未成立。

---

## 8. 数据审计推翻 desk/bed 的 A 结论（2026-11-08）

- `audit_run.py` 计算 action 与帧差相关：
  - wardrobe train run：0.747（可用）
  - test_same_desk_002：−0.144（不可用）
  - test_bed_001：−0.016（不可用，手持）
- 结论：desk/bed 不能用于 A；它们的“失败”首先是 action 标签没有解释画面变化。
- 目前唯一有效 A：wardrobe test_same。
