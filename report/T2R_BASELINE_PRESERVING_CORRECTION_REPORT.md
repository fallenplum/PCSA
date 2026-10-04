# T2R Baseline-Preserving Correction Field Repair

## 设计

本轮保留 B0 主路径的实现和训练协议：

\[H=Encoder(X_{1:K}),\quad p=\frac{\sum_km_kH_k}{\sum_km_k},\quad \hat Y^{B0}=SOH_K+D_0(p).\]

新增分支只做：

\[e_p=E_p(p),\quad e_h=E_h(h),\quad (\gamma_h,\beta_h)=MLP([e_h,e_s]),\quad \delta_h=W_\delta(\gamma_h\odot e_p+\beta_h),\]
\[\hat Y=SOH_K+D_0(p)+\alpha\delta,\qquad \alpha_{init}=0.\]

R1 和 R2 使用完全相同的 branch 参数结构。R1 输入 `E_s(0)`，R2 输入同一 battery 的 encoded `SOH_K`。没有 cross-attention、multi-scale、MoE、Mamba、physics loss 或 auxiliary supervision。

R0 直接复用 T1 A1 seed 2024 四折结果；R1/R2 新增 8 个 fits。

## 结果

| Fold | R0 B0 (%) | R1 history-horizon (%) | R2 state-conditioned (%) | R1 相对 R0 改善 | R2 相对 R0 改善 |
|---|---:|---:|---:|---:|---:|
| HUST | 1.687502513 | 1.615119496 | 1.674937876 | 0.072383017 | 0.012564637 |
| ISU_ILCC | 1.700294070 | 1.621889703 | 1.649138364 | 0.078404367 | 0.051155706 |
| RWTH | 1.973151544 | 1.938179530 | 1.936723216 | 0.034972014 | 0.036428328 |
| MATR | 1.670496312 | 1.643822937 | 1.647047157 | 0.026673376 | 0.023449155 |
| 四折均值 | 1.757861110 | 1.704752916 | 1.726961653 | 0.053108193 | 0.030899457 |

R1 在四折均值上比 R0 降低 **0.053108193 个百分点**，并在 4/4 folds 上优于 R0。R2 比 R0 降低 **0.030899457 个百分点**，也在 4/4 folds 上优于 R0；但 R2 比 R1 高 **0.022208737 个百分点**，只有 1/4 fold 优于 R1。因此本轮决策为 **R1_CORRECTION_ONLY_SUPPORTED**。

## baseline-preserving 审计

- R1/R2 的 base initial hash 与 R0 相同。
- 每个 fold 的 `alpha_initial=0`，初始化输出与参考 B0 base output 的最大绝对差为 0。
- R1/R2 总参数量相同，split、AdamW、训练预算和共同 epoch 的 DataLoader order hash 一致。
- 所有运行均未访问 outer test、未使用 target labels、未保存 checkpoint。
- 训练后 `alpha` 均学习到非零值，说明 correction branch 实际参与了优化；该事实不改变初始化等价性。

## 结论、优势与风险

**这次修复表明，baseline-preserving correction branch 本身有 development-level 增益；在相同 correction capacity 下，R1 的无 state control 反而优于 R2。** 当前结果支持“轻量 history-horizon correction 有用”，不支持“加入 SOH_K state conditioning 会带来额外增益”。

优势：B0 主路径没有被替换；`alpha=0` 给出严格的初始化等价性；R1/R2 的 correction capacity 和优化条件一致，能够直接检验 state conditioning 的额外贡献。

风险：本轮只有 seed 2024 和四个 development folds；R1 的均值增益为 0.053108 个百分点，仍需多种子确认。R2 的负向相对结果可能与 state feature 的参数化或当前 correction width 有关，不能推广为 state conditioning 在所有 decoder 中无效。

置信度：对初始化等价、工程匹配和本轮四折结果为高；对跨 seed、跨 outer LODO domain 的机制结论为中低。

## 文件

- 配置：`configs/T2R_BASELINE_PRESERVING_CORRECTION_LOCK.json`
- Runner：`scripts/run_t2r_baseline_preserving_correction.py`
- 汇总：`results/t2r_baseline_preserving_correction/summary_by_cell.csv`
- 审计：`audit/T2R_BASELINE_PRESERVING_CORRECTION_AUDIT.json`

## 拓展思考

若继续，优先对 R1 做三种子确认；R2 暂不扩展复杂化。若要解释 R2 低于 R1，应单独审计 `SOH_K` state embedding 的尺度和 FiLM 参数化，避免同时改变 correction branch 的其他结构。
