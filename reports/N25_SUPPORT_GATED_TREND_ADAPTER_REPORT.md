# N25 Source-Support-Gated Trend Adapter Audit

Protocol decision: **STOP_SUPPORT_GATED_TREND_NO_INNER_GATE**.

## Question

N13 的趋势校正在 source-validation 上有效、但在 outer HUST 上显著恶化。本轮检验：只用 source-train 的 robust support statistics 估计前缀是否越过训练支持域，并在越界时衰减同一个趋势校正；是否能恢复 unseen source-domain 稳定性。

## Cells

| Cell | Definition | Fits | Inner holdout MAPE | Relative gain vs H0 |
|---|---|---:|---:|---:|
| I0 | Exact N14 absolute-prefix H0 control, reused | 12 | 3.180597 | — |
| I1 | Exact N13 trend correction, ungated | 12 | 3.202651 | -0.022054 pp |
| I2 | Same correction multiplied by exp(-max(0, rms robust-z − 2)^2) | 12 | 3.158731 | 0.021866 pp |

## Results

- I1 vs H0: **-0.022054 pp**, positive pairs 5/12.
- I2 vs H0: **0.021866 pp**, positive pairs 6/12; positive seed means 2/3; positive task means 1/4.
- I2 vs I1: **0.043920 pp**, so gating improves on the ungated correction on average, but this is not a comparison to H0.
- The support gate is source-train-only. In the recorded tasks its mean was below one on source validation and was near one for some inner domains; it does not use inner-domain labels or target statistics.

## Decision

I2 does not pass the locked promotion gate (mean gain ≥0.03 pp, ≥9/12 positive pairs, ≥3/4 positive tasks and 3/3 positive seeds). It is therefore **stopped and not promoted to outer LODO**. The result supports a narrower statement: support gating can reduce the instability of the ungated trend adapter, but the resulting correction is still not a stable improvement over H0.

## Evidence boundary

This is an inner source-domain screen. It does not prove that the gate would repair the HUST outer failure, and it does not establish a final architecture. The gate threshold 2.0 and robust-z definition were locked before the formal fits; no threshold sweep was run.

## Audit

Independent artifact audit: **PASS**. All expected rows are present; candidate core initial hashes match their H0 controls; inner holdout data were excluded from training and epoch selection; outer target was not accessed; support diagnostics are present; no checkpoints or persistent smoke outputs remain.

## 优势

- 只改变校正分支的 source-support gate，H0 主路径、输入、优化器和选择协议保持不变。
- I1/I2 参数量相同，能把门控作用与趋势分支本身分开。

## 劣势（风险）

- 四个 inner task 仍是有限且相关的 source-domain 组合；支持距离是统计代理，不是物理域距离。
- I2 的平均增益接近门槛但稳定性不足；继续调阈值会变成验证集搜索，因此按锁定规则停止。

## 置信度评级

对本轮 artifact 完整性与停止门判断为**高**；对支持门能否在完整 outer LODO 提升泛化为**低**。
