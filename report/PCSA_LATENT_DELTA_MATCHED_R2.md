# PCSA Latent Delta Matched-Information R2

状态：**COMPLETE**；reference=`NoExplicitODS-Ref`；outer test=`sealed`。

本阶段固定 `latent_delta_mode=both`，四个变体均使用 384 维 delta projection 输入，参数量和 LayerNorm 宽度保持一致。`train_mean` profile 仅由 source-train batteries 按 prefix context 计算，并在每个 epoch 更新。

| Comparison | Mean effect (pp) | SD (pp) | Positive cells |
|---|---:|---:|---:|
| cumulative_at_local_true | -0.11117502500699128 | 0.09653320383954687 | 1/6 |
| cumulative_at_local_mean | -0.09988458538288265 | 0.05726082564144551 | 0/6 |
| local_at_cumulative_true | -0.050438631794520315 | 0.06493056931276434 | 1/6 |
| local_at_cumulative_mean | -0.03914819217041169 | 0.07518954542189833 | 2/6 |
| interaction | 0.011290439624108584 | 0.07688597515782655 | 4/6 |

正值表示将 battery-specific delta 替换为 source-train mean 后验证误差上升，因此支持对应真实 delta 信息有益。interaction 使用 `D00-D10-D01+D11`。

## Claim boundary

R5 只使用 CALCE/MICH development validation K100；没有读取 outer-test labels。严格重复参考的观测噪声范围为 0 pp，因此不报告有限 effect/noise ratio；任何接近零的效应仍需按方向一致性和跨 fold 稳定性解释。
