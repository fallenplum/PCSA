# T0 — Target-Coordinate Shift Audit

**Decision: `T0_STRONG_SUPPORT`**

本阶段只审计 target coordinate 的 source-only 统计机制，没有训练新网络，也没有打开 held-out target 的 outer test。

## 1. Question

固定 K=100，比较绝对未来 SOH、真实电池状态锚定坐标和常数锚定负对照是否产生跨 source-domain discrepancy contraction。该实验检验机制假设，不把它当作已成立前提。

## 2. Leakage audit

- Development folds: `HUST, ISU_ILCC, RWTH, MATR`。每个 fold 只使用对应 split manifest 的 `train` 电池。
- held-out target rows、labels 和 target-domain statistics 未进入分析结构；Na/Zn 未使用。
- NPZ 容器被一次性打开，但统计结构只由 source-train 行构造；详见 `The compressed canonical NPZ container is opened once; all fold-level statistics are constructed only from split[train] rows. Held-out target rows are never placed in analysis structures.`。
- Corpus SHA256: `431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d`。

## 3. Primary results

- Gate A: **PASS**，4/4 folds。
- Gate B: **PASS**，4/4 folds。
- Gate C: **PASS**（supportive only），3/4 folds。

### Gate A fold summary

| Fold | h=50 | h=100 | h=200 | fold gate |
|---|---:|---:|---:|---|
| HUST | CR_B=0.016, CI97.5=0.020 | CR_B=0.037, CI97.5=0.047 | CR_B=0.226, CI97.5=0.290 | PASS |
| ISU_ILCC | CR_B=0.009, CI97.5=0.011 | CR_B=0.022, CI97.5=0.028 | CR_B=0.122, CI97.5=0.152 | PASS |
| RWTH | CR_B=0.008, CI97.5=0.011 | CR_B=0.023, CI97.5=0.029 | CR_B=0.131, CI97.5=0.164 | PASS |
| MATR | CR_B=0.007, CI97.5=0.009 | CR_B=0.016, CI97.5=0.021 | CR_B=0.104, CI97.5=0.134 | PASS |

### Descriptive cross-fold means

四个 fold 的简单均值仅作描述，不把 fold 当作独立重复样本进行 t-test。

| Horizon | mean CR_B anchor | mean ED contraction | mean W1 contraction | mean ED prevalence |
|---:|---:|---:|---:|---:|
| 50 | 0.010 | 0.922 | 0.881 | 0.964 |
| 100 | 0.024 | 0.873 | 0.820 | 0.940 |
| 200 | 0.146 | 0.682 | 0.617 | 0.774 |

### Gate B fold summary

| Fold | h=50 | h=100 | h=200 | fold gate |
|---|---:|---:|---:|---|
| HUST | ED C=0.896, P=0.952 | ED C=0.839, P=0.905 | ED C=0.589, P=0.714 | PASS |
| ISU_ILCC | ED C=0.926, P=0.952 | ED C=0.880, P=0.952 | ED C=0.709, P=0.810 | PASS |
| RWTH | ED C=0.929, P=0.952 | ED C=0.875, P=0.905 | ED C=0.697, P=0.762 | PASS |
| MATR | ED C=0.937, P=1.000 | ED C=0.898, P=1.000 | ED C=0.731, P=0.810 | PASS |

完整逐 fold、逐 horizon、逐 coordinate 数值见 `results/t0_target_coordinate_shift/per_fold_horizon_summary.csv`、`between_domain_variance.csv` 和 `pairwise_contraction_prevalence.csv`。

## 4. Specificity control

C2 使用每个 fold 的 source-train 全体 SOH(K) 均值作为常数锚点。它没有电池特异性，因此不能被真实 anchor 的收缩效果替代。C2 的逐 fold 数值与 anchor 同时保存在 summary 和 sensitivity 表中。

## 5. Domain-identifiability diagnostic

分类器为 StandardScaler + class-balanced LogisticRegression，固定 stratified 5-fold、seed=2024，无调参。

| Fold | Coordinate | Balanced accuracy | Macro-F1 |
|---|---|---:|---:|
| HUST | abs | 0.729 ± 0.066 | 0.681 ± 0.066 |
| HUST | anchor | 0.600 ± 0.023 | 0.514 ± 0.029 |
| HUST | const | 0.729 ± 0.066 | 0.681 ± 0.066 |
| ISU_ILCC | abs | 0.846 ± 0.052 | 0.833 ± 0.056 |
| ISU_ILCC | anchor | 0.778 ± 0.036 | 0.768 ± 0.030 |
| ISU_ILCC | const | 0.846 ± 0.052 | 0.833 ± 0.056 |
| RWTH | abs | 0.765 ± 0.038 | 0.719 ± 0.052 |
| RWTH | anchor | 0.584 ± 0.074 | 0.471 ± 0.073 |
| RWTH | const | 0.765 ± 0.038 | 0.719 ± 0.052 |
| MATR | abs | 0.766 ± 0.041 | 0.715 ± 0.034 |
| MATR | anchor | 0.618 ± 0.042 | 0.516 ± 0.050 |
| MATR | const | 0.766 ± 0.041 | 0.715 ± 0.034 |

## 6. Small-domain sensitivity

预注册保留 all n≥3、去除 CALCE、去除 UL_PUR、同时去除 CALCE/UL_PUR 四种描述性切片；未按结果删除其他困难域。详见 `sensitivity_small_domains.csv`。

- `all_n_ge_3`：anchor 平均 B contraction=0.940，平均 ED contraction=0.825。
- `exclude_CALCE`：anchor 平均 B contraction=0.940，平均 ED contraction=0.826。
- `exclude_UL_PUR`：anchor 平均 B contraction=0.940，平均 ED contraction=0.825。
- `exclude_CALCE_UL_PUR`：anchor 平均 B contraction=0.940，平均 ED contraction=0.826。

## 7. Theory-facing decomposition

每个 domain 的 SOH(K)、未来 SOH 和真实 anchor 残差均按等 domain 权重计算。Pearson/Spearman 只描述关联，不提供因果证据。详见 `state_decomposition.csv`。

## 8. Existing M4 linkage (secondary)

M4 仅从 `codex/pcsa-forensic-r1` 的审计 CSV 复用，不参与 T0 gates；当前 T0 的四个 fold 与 M4 交集仅是描述性关联。

- HUST: M4 anchor gain=0.05616047560811532 pp; source=`pcsa/codex/pcsa-forensic-r1:results/pcsa_minimality_m4_r4/m4_per_fold.csv`。
- ISU_ILCC: M4 anchor gain=0.04849657019275866 pp; source=`pcsa/codex/pcsa-forensic-r1:results/pcsa_minimality_m4_r4/m4_per_fold.csv`。
- RWTH: M4 anchor gain=0.41420031324026896 pp; source=`pcsa/codex/pcsa-forensic-r1:results/pcsa_minimality_m4_r4/m4_per_fold.csv`。
- MATR: M4 anchor gain=0.22844837795667594 pp; source=`pcsa/codex/pcsa-forensic-r1:results/pcsa_minimality_m4_r4/m4_per_fold.csv`。
- Secondary Spearman(M4 gain, B contraction) = 0.000, p=1.000（仅描述性）。
- Secondary Spearman(M4 gain, ED contraction) = 0.000, p=1.000（仅描述性）。
- Secondary Spearman(M4 gain, W1 contraction) = 0.000, p=1.000（仅描述性）。

## 9. Figures

- `T0_A_discrepancy_contraction.png/.pdf`
- `T0_B_energy_heatmaps.png/.pdf`
- `T0_C_pairwise_scatter.png/.pdf`
- `T0_D_domain_identifiability.png/.pdf`
- `T0_E_state_decomposition.png/.pdf`

## 10. Decision

最终决策为 **`T0_STRONG_SUPPORT`**。

- `T0_STRONG_SUPPORT` 才会授权 T1；当前脚本不会自动启动 T1。
- 若不是 `T0_STRONG_SUPPORT`，不得据此构建 State-Anchored Transformer。
- 当前结果即使显示统计收缩，也不等同于预测增益或因果机制。

## 11. Claim boundary

本审计最多支持 source-only target-distribution contraction 的统计描述；它不证明 SOH(K) 是域状态的因果充分统计量，也不证明任何新架构已被验证。
