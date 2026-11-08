> **2026-11-08 审查修正：本文是 Claude 初稿，不是验收结论。**
> 初稿的动作时序有错（用 `row_t` 的动作配 `x_t→x_{t+1}`），已修复并重训；旧数字作废。
> 最新复测与问题清单见 `data/results/T6/REVIEW.md`；架构/Viewer 的 P0 修复由 Claude 负责。
> 当前结论：A 在同场景 test 成立（0.0216 vs 0.0651）；跨位置 test 失败（0.2639 vs 0.2304）；B/分组不支持。

# Claire T6 架构设计说明

## 1. 核心洞察

旧 pilot B 失败的根本原因：**动作在 decoder 才注入，encoder 只看当前帧**。这让探针无法区分"encode 了什么是动作表征、什么是场景"。同时，预测任务本身可能诱导 encoder 学**纯位移**而不是**场景结构**。

解决方案：**多任务共同学习**，让不同目标相互制约：
- 动作预测偏向学"我动了什么改变了"（dynamics）
- 场景重建偏向学"画面中稳定的部分是什么"（structure）
- attention/slot 偏向学"哪些像素聚在一起"（grouping）

三个目标同时出现，encoder 被迫找出**既能预测动作、也能稳定重建、也能分组的表征**。

---

## 2. 架构：Slot Attention Action-Conditioned Predictor (SACP)

```
Input Frame (320×240)
    ↓
[Encoder CNN] → z_current (256 dim)
    ↓
[Slot Attention] → K slots × 32 dim 
    │              (每个 slot 是一个空间对象/区域)
    ↓
[Action Conditioning]
    │ z_slots: K × 32
    │ action: [Δpan, Δtilt] → a_emb (32 dim)
    │
    └─ z_slots_action = z_slots + a_emb (broadcast)
    ↓
[Multi-Task Head]
    ├─ [Decoder] → x_pred (next frame, 320×240)
    ├─ [Decoder] → x_recon (current frame reconstruction, 320×240)
    ├─ [Slot Spatial Decoder] → mask_slots (K × 320×240, soft masks)
    └─ [Action Probe Head] → action_pred ([Δpan, Δtilt])
```

**关键设计**：
- **Slot Attention**：学出 K 个 slot（每个独立持续运行），逼迫模型自动发现"聚集在一起的东西"
- **Action 在 slot 后注入**：action_pred 头直接从 slots 预测动作 → 如果 slots 没有捕捉到动作信息，这个头会失败
- **当前帧重建**：强制 encoder + slots 捕捉**稳定结构**，而不只是为下一帧预测调整
- **mask 可视化**：看 attention 有没有学出有意义的分组

---

## 3. 损失函数（互相制约）

```python
L_total = α·L_pred + β·L_recon + γ·L_action + δ·L_mask_reg

L_pred     = MSE(model(x_t, a) → x_pred, x_{t+1})
L_recon    = MSE(decode(slots) → x_recon, x_t)
L_action   = MSE(action_head(slots) → a_pred, a)
L_mask_reg = Σ H[masks] + Σ(1 - |masks|²)  
             # 鼓励 masks 稀疏/聚集，不要平铺
```

**为什么有效**：
- 如果 L_pred 太强，encoder 学纯位移 → L_action 会告诉你"slots 里根本没有动作信息"
- 如果 L_recon 太强，slots 被迫保留所有细节 → mask_reg 让它只保留有意义的分组
- 三个目标平衡 → encoder 被逼找"既可预测、也可重建、也可分组"的特征

---

## 4. 实验设置

### 4.1 数据划分（防泄漏）
- **train / val / test** 按 **run 级别**（125 个 chunk 不打乱）
- train: 100 runs → ~7,900 pairs
- val: 15 runs → ~1,200 pairs
- test: 10 runs → ~800 pairs
- **跨 chunk 的对**禁用（chunk 间有 60s 冷却，动态不连续）

### 4.2 基线
1. **True**: 真实 Δpan/Δtilt
2. **Zero action**: a = [0, 0]
3. **Shuffle action**: 打乱动作标签（同一 batch 内随机排列）
4. **Copy last frame**: x_pred = x_t（平凡解）
5. **Mean frame**: x_pred = mean(所有 x_{t+1})（平凡解）

---

## 5. 失败排查清单

每个指标都对应一种失败模式：

| 指标 | 看什么 | 失败信号 |
|---|---|---|
| L_pred only | 是否有位移信号 | 没降 → 动作太弱或对齐泄漏 |
| L_pred vs Copy-last | 是否学到比平凡解更好 | pred > copy-last → 学到的不是结构 |
| L_pred: True vs Zero | 动作有没有帮助 | True ≈ Zero → 动作被忽视 |
| L_pred: True vs Shuffle | 动作顺序有没有关系 | True ≈ Shuffle → 对齐泄漏 |
| L_recon vs L_pred | 重建和预测是否冲突 | 一个好一个差 → 架构问题 |
| L_action | slots 里有没有动作信息 | 预测不出 Δpan/Δtilt → slots 没学到 |
| masks | 是否学到有意义的分组 | 全部平铺 → 不稀疏或相同 |

---

## 6. 可视化（实时叠加）

同一窗口，四个子窗口：

```
┌─────────────┬─────────────┐
│   Input     │  Prediction │
│   (x_t)     │  (x_pred)   │
├─────────────┼─────────────┤
│ Recon       │  Error Map  │
│ (x_recon)   │  |x_pred-x| │
└─────────────┴─────────────┘

Attention Masks (overlay on input):
  Mask 0: ████░░░░ (透明度 α 叠加)
  Mask 1: ░░░░████
  ...

Text overlay:
  Δpan/tilt (true): [+5.2, -1.1]
  Δpan/tilt (pred): [+4.8, -0.9]
  L_pred: 0.0095
  L_recon: 0.0078
  L_action: 0.012
```

---

## 7. 在线更新策略（可选，暂不用）

- 采集 → 即时加入 val buffer（不训练）
- 每晚 batch 结束 → 用新数据 fine-tune（3 epochs，冻结 encoder）
- 回滚点：每次 checkpoint（可恢复）

---

## 8. 交付物

1. `models/sacp.py` — 架构定义
2. `train.py` — 训练循环 + 评估
3. `viewer_realtime.py` — 实时可视化入口
4. `data/splits.json` — 固定的 train/val/test 划分
5. `results/T6_smoke_metrics.json` — smoke 运行结果
6. `docs/handoffs/T6.md` — 命令、延迟、失败点

---

## 9. 为什么这样设计能"让理解原生产生"

✓ **没有预训练**：从零初始化
✓ **没有人类标签**：只有帧、动作、时间戳
✓ **没有语义干预**：mask 不被说成"物体分割"
✓ **多目标制约**：真实信号源自三个独立任务的张力，不是一个目标的侥幸
✓ **可追溯**：每个失败都能看到具体指标和 attention，而不是黑盒 loss
✓ **阶段型**：当前只验证 A（动作进入预测）+ B 改进（slots 能不能分离动作vs场景）

