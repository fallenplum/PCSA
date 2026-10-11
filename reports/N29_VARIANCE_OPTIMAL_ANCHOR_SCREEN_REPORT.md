# N29 Variance-Optimal Anchor Screen

## Research question

T0R measured a source-domain mean-variance optimum near lambda=1.15 at horizon 100. N29 tests whether that fixed scale transfers to prediction on source-internal unseen domains without adding parameters.

## Matched protocol

- Exact H0 GlobalConv + four-layer Transformer + masked mean + direct 128-query head; 807,652 parameters.
- Fixed lambda=1.15, selected before N29 from the T0R source-train-only audit. No N29 inner-holdout labels were used to choose it, and no lambda sweep was run.
- Four nested tasks and seed 2024. H0 controls are reused from the same N14 task/seed artifacts.
- Only the coordinate target changes: encoded residual target `y - lambda*y_anchor - (lambda-1)*4`, with `SOH=0.8+0.2*y`.
- Outer targets, inner holdout training and inner holdout checkpoint selection were forbidden. No checkpoint or dense prediction array was retained.

## Results

| Metric | Result |
|---|---:|
| Mean inner gain (pp) | +0.003051 |
| Positive task means | 2/4 |
| Lambda | 1.15 |

Task gains (H0 minus lambda=1.15, pp):

- `outer_HUST__inner_ISU_ILCC`: -0.619473
- `outer_ISU_ILCC__inner_MATR`: -0.268882
- `outer_RWTH__inner_Stanford_2`: +0.809410
- `outer_MATR__inner_Tongji`: +0.091148

## Decision

**STOP_N29_LAMBDA_SCREEN**。预注册 screen gate 要求 mean gain ≥ 0.02 pp 且至少 3/4 个任务为正；实际为 +0.003051 pp、2/4。T0R 的方差压缩统计不能被解释为预测误差增益，因此不补剩余 seeds，也不把固定 lambda anchor 纳入最终网络。

## Independent audit

Artifact audit: **PASS**。审计了 4 个候选 manifest、锁定文件和 runner 哈希、参数量、lambda 锁定、数据边界、有限指标、summary 唯一性、无 checkpoint/dense arrays 和无持久 smoke 输出；H0 复用文件路径也逐任务核验。审计验证 artifacts 完整性，不重新训练或重算每个梯度。

## Claim boundary

N29 is a single-seed source-internal unseen-domain screen. It does not prove that all anchor scaling is useless, but this pre-registered fixed scale does not justify a multi-seed or outer-Lodo continuation.
