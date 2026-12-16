# Night pilot：wardrobe / 01:00–06:00

## 数据

- 10,010 帧；125 个正式 chunk；125×80 + 预检 10；
- 时间：01:00–06:00；place=`wardrobe`；note=`night_quiet`；
- 320×240；无人员/床/黑屏；抽样亮度均值稳定在 112.5 左右；
- 每个 chunk 80 步，小步 random（max-step 12），chunk 间冷却 60s；
- 没有外部运动标注，C 暂不能做。

## Pilot 设置

- 按 run 划分：100 train / 25 val（run 级别，不按帧打乱）；
- 7,900 train pairs / 1,975 val pairs；
- 64×64 RGB；小 CNN encoder-decoder；6 epochs；1 seed；
- True：真实 Δpan/Δtilt；None：动作置零（单独训练）；
- Shuffle：True 模型 + 打乱动作评估。

## A：动作预测

| 条件 | val MSE (normalized) | 相对 None |
|---|---:|---:|
| True | **0.0111** | **−38.7%** |
| None | 0.0181 | — |
| Shuffle | 0.0511 | +182.7% |
| Copy last frame | 0.1495 | +726% |

- True 明显优于 None/Shuffle；动作信息确实进入预测。
- Copy-last 基线远差于模型，排除“只是复制上一帧”。
- 但预测图偏模糊，主要学到低频结构/运动趋势，不是清晰重建。

## 为什么 None 也会出现视角变化

None 没有动作输入，但它仍然看到当前帧，并在训练中见过大量“下一帧相对当前帧的位移”。MSE 最优解不是“保持不动”，而是输出一个**平均的、模糊的下一帧**；在随机小步数据里，这个平均未来仍可能带一点整体位移/视角变化。  
所以“None 有变化”不等于“它知道动作”；它只是学到了数据里的平均转移。Shuffle 变差才说明动作标签必须与画面对应。

## B：动作探针

| 模型 | Δpan R² | Δtilt R² |
|---|---:|---:|
| True | 0.780 | 0.833 |
| None | 0.825 | 0.862 |

- 两个模型都能从 encoder latent 读出动作；True 并不比 None 高。
- 不能声称“动作被压缩进了专用表征”；B 在当前架构下**不支持/被混淆**。
- 原因候选：encoder 只吃当前帧，动作在 decoder 才注入；探针可能利用场景/轨迹相关性，而非动作本身。

## 结论（只说到数据允许的地方）

- 在单一地点、单一时段，动作条件预测成立（A）。
- B 不成立：动作可读，但不是 True 模型特有。
- 不能声称跨场景/跨时间泛化；还没有 C/E。
- 这批数据适合做“夜间基线”，不适合单独支撑“时间/地点结构”报告。

## 下一步

1. 多地点、多时段数据（desk 白天/傍晚/深夜；其他位置）；
2. time-aware vs time-blind；
3. 3 seeds + CI；
4. 改进 B：在动作融合后的 recurrent state 上做探针，或换 action-conditioned latent；
5. 加外部运动/遮挡事件，做 C。

图：`metrics.png`（三柱）、`predictions.png`（输入/目标/True/None/Shuffle）。
