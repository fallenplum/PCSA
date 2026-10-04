# T2R baseline-preserving correction：多种子确认

## 实验范围

本轮严格保持 T2R 主路径和 correction branch 不变，只补充三种子确认。R0 复用 T1 A1 的既有结果；R1/R2 的 seed 2024 复用已完成的 T2R 结果；新增 seed 42、3407 的 R1/R2 共 16 个 fits。总计 36 条结果行，其中复用 20 条、新拟合 16 条。没有访问 outer test，没有使用 target labels，没有保存 checkpoint。

主路径保持为：

\[H=Encoder(X_{1:K}),\quad p=\frac{\sum_km_kH_k}{\sum_km_k},\quad \hat Y=SOH_K+D_0(p)+\alpha\delta.\]

R1 使用 `E_s(0)`，R2 使用同一 battery 的 encoded `SOH_K`；两者 correction 参数结构完全相同，`alpha` 初始化为 0。

## 三种子结果

| Cell | seed 42 | seed 2024 | seed 3407 | 三种子均值 |
|---|---:|---:|---:|---:|
| R0 current A1 | 1.779190 | 1.757861 | 1.702357 | 1.746469 |
| R1 history-horizon residual | 1.735528 | 1.704753 | 1.712420 | 1.717567 |
| R2 state-conditioned residual | 1.725640 | 1.726962 | 1.713877 | 1.722160 |

相对 R0，R1 三种子均值改善 **0.028902 个百分点**，并在 3 个 seed 中 2 个优于 R0；R2 三种子均值改善 **0.024310 个百分点**，也在 3 个 seed 中 2 个优于 R0。R2 相对 R1 平均高 **0.004592 个百分点**，仅 1/3 seed 优于 R1。

## 审计结论

- 审计状态：**PASS**。
- 每个 seed/fold 的 R0、R1、R2 初始 base hash 一致。
- R1/R2 均满足 `alpha_initial=0`，且初始化输出与 B0 参考输出最大绝对差为 0。
- 三个 cell 的 split、超参数和共同 epoch 的 DataLoader order hash 一致；R1/R2 参数量一致。
- 完成状态为 `COMPLETE`，总行数 36；未产生 checkpoint 文件。

## 结论、优势与风险

**多种子证据支持 R1 的轻量 history-horizon residual correction 具有稳定但幅度较小的 development-level 增益；不支持把 state conditioning（R2）作为当前首选。**

优势：补充了 seed 42、2024、3407；R0 与新增分支在同一四折 development 协议下匹配；初始化等价性和数据隔离有可审计证据。

风险：仍是四个 development folds，不是新的 outer LODO 评估；R1 的改善只有 0.028902 个百分点，且 seed 3407 轻微退化（-0.010063 个百分点）。因此不能把该增益宣称为跨域最终结论。

置信度：工程匹配和数据隔离为**高**；R1 在当前 development protocol 的多种子方向为**中**；对 outer LODO 泛化为**低**。

## 文件

- 配置：[T2R_MULTISEED_CONFIRMATION_LOCK.json](../configs/T2R_MULTISEED_CONFIRMATION_LOCK.json)
- Runner：[run_t2r_multiseed_confirmation.py](../scripts/run_t2r_multiseed_confirmation.py)
- 汇总：[summary_across_seeds.csv](../results/t2r_multiseed_confirmation/summary_across_seeds.csv)
- 对比：[contrasts_by_seed.csv](../results/t2r_multiseed_confirmation/contrasts_by_seed.csv)
- 审计：[T2R_MULTISEED_CONFIRMATION_AUDIT.json](../audit/T2R_MULTISEED_CONFIRMATION_AUDIT.json)

## 拓展思考

若进入下一阶段，优先固定 R1 并在预注册的 outer LODO protocol 中验证；不要因 R2 未超过 R1 而继续叠加 decoder 复杂度。
