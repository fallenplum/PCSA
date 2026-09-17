# Residual Principle Audit v1: Protocol Lock

## Variants

- R0 `no_residual`: 完整冻结 PCSA base predictor，不启用 residual branch。
- R1 `additive`: 与 R2 相同的 causal GRU residual adapter，物理空间使用 `base_real_soh + delta`。
- R2 `multiplicative`: 与现有 Candidate A 一致，使用 `base_real_soh * (1 + correction)`。
- R3 unbounded additive：第一阶段不运行，除非 R1/R2 结果无法区分且需要诊断 bound 影响。

## Fold lock

| fold | train | validation | test | split SHA256 |
|---:|---|---|---|---|
| 0 | 其余 10 个 family | MATR | HUST | `651e6376386953aee8b195b138e259fd5eb13c0c594c4a566c5212cdb3262829` |
| 1 | 其余 10 个 family | Stanford | MATR | `b433a95e58ba39b250d16161ca51132535671276553e0cb297d095fda0a70f4b` |
| 2 | 其余 10 个 family | HUST | Stanford | `90167b9af022e4681457c1b5e056edf37c14a3187cfee1abebc88469e655c45d` |

## Frozen training

- training seed：`2024`。
- projection dim：`32`；hidden dim：`64`；anchor count：`32`。
- epochs：`15`；patience：`5`；batch size：`4`；eval batch size：`4`。
- AdamW：learning rate `2e-4`；weight decay `3e-3`。
- task weight `0.98`；smoothness weight `0.02`；min delta `2e-6`。
- R2 correction bound：relative `0.08`。
- R1 correction bound：`0.08 * train_base_real_soh_median`，按 fold 独立计算。

R1 的 `correction_bound` 参数直接使用下表中的绝对 SOH bound，因此 additive 分支实际执行 bounded `tanh` correction，而不是只在 metadata 中声明边界。

| fold | train base real SOH median | R1 absolute bound |
|---:|---:|---:|
| 0 | `0.904589832` | `0.072367187` |
| 1 | `0.906445324` | `0.072515626` |
| 2 | `0.905273438` | `0.072421875` |

## Test and statistics

每个 variant 先在其 validation split 选择 checkpoint 并写入 `VALIDATION_LOCK.json`，之后只允许一次 test evaluation。测试使用同一 fold 的 test batteries；不读取 test target 参与训练或 checkpoint 选择。

paired bootstrap 为 10,000 次 battery-stratified resampling，family 内有放回抽取，seed `73021`；R1/R2/R0 的 cell pairing 由完全相同的 `file_name`、family 和 valid-point count 对齐。

## Gate

第一阶段只有在 R2 aggregate family-macro MAPE < R1 且至少 2/3 held-out families 改善时，才进入多 seed confirmation。否则不启动多 seed，也不进入 CALB、四域外部验证或其他新实验。
