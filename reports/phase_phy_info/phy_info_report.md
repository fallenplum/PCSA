# Phase PHY-Info: Analytical Physical Resistance State & Ordered Evolution Path Verification Report

**Base Commit**: `db3a1a4` (`codex/phase6-ce-mamba-main`)  
**Execution Mode**: Pure CPU ONLY (zero GPU training, zero deep models, zero `dt` modulation, zero HP/model search)  
**Data Scope**: Strictly `Train_578` ONLY (`VAL_183` and sealed `Test_171` never accessed: `val_accessed = False`, `test_accessed = False`)

---

## 1. Experimental Protocol & Leakage-Free Audit

1. **Data Purity & Analytical Resistance $R^*$**:
   - Verified `Train_578` ordered ID SHA256 (`56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1`) across cached physical waveforms, causal temperatures, metadata, and CSGEL `DQ-Corrected` EOL labels.
   - Recomputed unclipped closed-form analytical OLS piece-wise effective resistance $R^*$ ($V_{\text{obs}} - U_{\text{init}} = R^* i_c$) across 8 charge + 8 discharge voltage quantile bins. Inside each CV fold, the physical upper bound $R_{\max}$ (`p99.5` of positive fold-train $R^*$: `0.4840`–`0.5127 V/C`, $R_{\min}=0.002\text{ V/C}$) and all robust standardizers (`median` imputation + `mean/std` + $5\tanh(z/5)$ bounded clip, binary masks preserved in `[0,1]`) were fitted **strictly on the fold training split**.
2. **Fixed 5-Fold Group CV (`aging_condition_id`) & Fixed Probe**:
   - Partitioned `Train_578` (271 unique `aging_condition_id` groups) into 5 deterministic condition-disjoint folds (`n_va = [136, 110, 116, 108, 108]`, zero shared conditions between train and validation folds).
   - Used an **identical fixed-regularization B3 36-knot Trajectory Ridge solver** (`float64` exact Gram L-BFGS-B, fixed `lambda_ridge = 0.005`, optimizing cell-equal, prefix-equal future trajectory MSE; all 15 fold/arm solves converged to `||grad||_inf <= 1.60e-8`). Right-censored cells retained valid observed trajectory supervision.
3. **Probes & Common-Support Alignment**:
   - **`P0` (`d = 107`)**: Legal SOH dynamics + anchor (`common_anchor`, `soh_dyn`, `init_3cyc`, `latest_3cyc`) + causal `z_S` (static physics + causal temp) + compact `echem_by_S` (12d) + prefix one-hot.
   - **`P1` (`d = 231`)**: `P0` + 124 analytical $R^*$ state & order-invariant distribution features (`c_first` initial state, `c_last` current state, reference-relative $\Delta R$, prefix mean/std/quartiles, charge vs discharge separate), with all deltas computed **strictly on the same cell, same branch, and common valid voltage region support**.
   - **`P2` (`d = 303`)**: `P1` + 72 ordered **3-relative-window** ($[0,1/3), [1/3,2/3), [2/3,1]$ of valid prefix cycles $\le S$) evolution features (`W2-W1`, `W3-W2`, `W3-W1`, acceleration `(W3-W2)-(W2-W1)`, direction/flip rates, common-support window masks; **no hardcoded `c=25`**, **no raw per-cycle slopes**).
   - **`P2_perm_mid`**: Keep `c_first` and `c_last` fixed, jointly permute middle cycles (`vc[1:-1]`) and rebind to fixed time slots (`5` seeds: `101..105`), evaluated **separately per permutation** on frozen fold-trained `P2` weights before averaging metrics (zero Jensen prediction-averaging bias).
4. **Unit Test Hard Assertions (PASS)**:
   - Causal future-perturbation (`c > S`): `max|diff(P1)| = 0.0`, `max|diff(P2)| = 0.0` (machine exact zero leakage).
   - Middle-cycle permutation invariance of `P1`: `max|P1(orig) - P1(perm_mid)| = 1.67e-16` (`< 1e-12`), while `min|P2(orig) - P2(perm_mid)| = 1.0`.

---

## 2. Main 5-Fold Group CV Results (`Train_578` OOF)

| Arm | `d` | `CellChg MSE` | `PtChg MSE` | `PtMAPE (%)` | `CellMAPE (%)` | `PtMAE` | `MacroDS CellChg` | `RC (DQ) CellChg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P0`** | 107 | 0.0008354 | **0.0011036** | **2.5848%** | 2.1966% | **0.02358** | **0.0009049** | **0.0010482** |
| **`P1`** | 231 | 0.0008358 | 0.0012343 | 2.6780% | 2.1631% | 0.02429 | 0.0010883 | 0.0011123 |
| **`P2`** | 303 | **0.0008337** | 0.0012393 | 2.6555% | **2.1329%** | 0.02409 | 0.0011831 | 0.0011210 |
| **`P2_perm_mid`** (5 seeds) | 303 | 0.0009574 ± 5.6e-6 | 0.0014263 | 2.8528 ± 0.0124% | 2.3038% | 0.02591 | 0.0012641 | 0.0012498 |

By prefix `S` (`cell_change_mse` / `point_mape_pct`):
- `S=10`: `P0 = 0.0009417 (2.7173%)` → `P1 = 0.0009127 (2.7620%)` → `P2 = 0.0009374 (2.8129%)` (`P2_perm_mid = 0.0010043 ± 1.17e-5`)
- `S=25`: `P0 = 0.0008461 (2.5832%)` → `P1 = 0.0008683 (2.6994%)` → `P2 = 0.0008638 (2.6512%)` (`P2_perm_mid = 0.0009557 ± 1.06e-5`)
- `S=50`: `P0 = 0.0007918 (2.5049%)` → `P1 = 0.0007937 (2.6088%)` → `P2 = 0.0007753 (2.5602%)` (`P2_perm_mid = 0.0009166 ± 1.31e-5`)
- `S=100`: `P0 = 0.0007618 (2.5237%)` → `P1 = 0.0007696 (2.6345%)` → `P2 = 0.0007588 (2.5860%)` (`P2_perm_mid = 0.0009542 ± 1.06e-5`)

### Paired Cluster Bootstrap (`10,000` Resamples on `271` `aging_condition_id` Clusters, `ALL_S`)

| Comparison | Metric | `ref_mean` | `arm_mean` | `rel_imp (%)` | 95% Rel CI | `P(imp > 0)` | Improved Cells (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`P1 vs P0`** | `cell_change_mse` | 0.0008354 | 0.0008358 | **-0.05%** | [-12.09%, +9.48%] | 50.46% | 68.17% |
| **`P1 vs P0`** | `point_change_mse` | 0.0011036 | 0.0012343 | **-11.85%** | [-37.24%, +7.65%] | 16.31% | 69.38% |
| **`P1 vs P0`** | `point_mape_pct` | 2.5848% | 2.6780% | **-3.61%** | [-14.24%, +4.80%] | 24.99% | 64.19% |
| **`P2 vs P1`** | `cell_change_mse` | 0.0008358 | 0.0008337 | **+0.26%** | [-3.88%, +4.91%] | 51.09% | 59.00% |
| **`P2 vs P1`** | `point_change_mse` | 0.0012343 | 0.0012393 | **-0.41%** | [-3.06%, +2.78%] | 37.11% | 58.82% |
| **`P2 vs P1`** | `point_mape_pct` | 2.6780% | 2.6555% | **+0.84%** | [-0.83%, +3.00%] | 77.30% | 55.71% |
| **`P2 vs P0`** | `cell_change_mse` | 0.0008354 | 0.0008337 | **+0.20%** | [-14.94%, +13.28%] | 50.07% | 66.96% |
| **`P2 vs P2_perm_mid`** | `cell_change_mse` | 0.0009574 | 0.0008337 | **+12.92%** | [+7.75%, +17.42%] | 100.00% | 70.93% |

*(Note: `P2 vs P2_perm_mid` confirms `P2` learns weights sensitive to middle-cycle ordering under frozen intervention (`+12.92%`), but since `P2` itself only achieves `+0.26%` (`CI [-3.88%, +4.91%]`) over order-invariant `P1` and `+0.20%` (`CI [-14.94%, +13.28%]`) over `P0`, destroying order in `P2` merely induces variance/OOD error rather than proving real net predictive gain over `P1/P0`.)*

---

## 3. Domain Bifurcation, Fixed-Horizon & DQ-Corrected EOL Ranking

### A. Per-Dataset Cell Change MSE (`ALL_S`)

| Dataset (`n`) | `P0` MSE | `P1` MSE (`P1 vs P0`) | `P2` MSE (`P2 vs P1`) | `P2_perm_mid` MSE |
|---|---:|---:|---:|---:|
| `RWTH` (48) | 0.0009808 | 0.0006745 (**+31.23%**) | 0.0004746 (**+29.64%**) | 0.0007116 |
| `MICH` (30) | 0.0007158 | 0.0005803 (**+18.93%**) | 0.0005526 (**+4.77%**) | 0.0006807 |
| `MATR` (103) | 0.0008707 | 0.0007218 (**+17.10%**) | 0.0007057 (**+2.23%**) | 0.0008263 |
| `Stanford_2` (101) | 0.0007197 | 0.0006693 (**+7.00%**) | 0.0006677 (+0.24%) | 0.0007777 |
| `UL_PUR` (2) | 0.0000851 | 0.0000803 (+5.64%) | 0.0000791 (+1.49%) | 0.0000765 |
| `Tongji` (69) | 0.0003352 | 0.0003169 (**+5.46%**) | 0.0003068 (+3.19%) | 0.0003528 |
| `ISU_ILCC` (142) | 0.0009434 | 0.0009111 (+3.42%) | 0.0009011 (+1.10%) | 0.0009816 |
| `HUST` (44) | 0.0012177 | 0.0014042 (**-15.32%**) | 0.0014248 (-1.47%) | 0.0016611 |
| `CALCE` (5) | 0.0023112 | 0.0037805 (**-63.57%**) | 0.0047592 (-25.89%) | 0.0043196 |
| `SNL` (34) | 0.0008693 | 0.0017442 (**-100.64%**) | 0.0019598 (-12.36%) | 0.0022527 |

**Root Diagnosis**: While `P1/P2` improves **7 of 10 datasets** and **68.2% of cells**, global mean/macro metrics are completely offset (and reversed on `PtChg MSE`, `PtMAPE`, `MacroDS`, `RC_DQ`) by severe negative transfer in **`SNL` (`-100.6%`), `CALCE` (`-63.6%`), and `HUST` (`-15.3%`)**. Inspection confirms `SNL` and `CALCE` occupy extreme absolute impedance regimes ($R_{\text{med}} = 0.285$ and $0.281\text{ V/C}$ vs `0.050–0.111 V/C` in `HUST/MATR/RWTH/Stanford_2/ISU_ILCC`), causing cross-condition Ridge projections to extrapolate badly when extrapolating $R^*$-based predictions across unseen conditions (`aging_condition_id` Group CV).

### B. Fixed-Horizon Within-Domain Ranking (`ALL_VALID_DS`, Macro Spearman) & DQ-Corrected EOL Ranking

| Metric / Horizon | `P0` | `P1` | `P2` | `P2_perm_mid` |
|---|---:|---:|---:|---:|
| `S=10`, `h=500` total MSE / macro $\rho$ | 0.0016585 / 0.1914 | **0.0014335** / 0.3588 | 0.0016074 / **0.4353** | 0.0015534 / 0.3145 |
| `S=25`, `h=500` total MSE / macro $\rho$ | 0.0016125 / 0.2982 | **0.0014740** / 0.4768 | 0.0016114 / **0.4909** | 0.0014320 / 0.4662 |
| `S=50`, `h=500` total MSE / macro $\rho$ | 0.0013744 / 0.3245 | 0.0012557 / 0.5371 | **0.0011934** / **0.5856** | 0.0010959 / 0.5214 |
| `S=100`, `h=500` total MSE / macro $\rho$ | **0.0013348** / 0.3108 | 0.0014932 / 0.5310 | 0.0013370 / **0.5740** | 0.0014404 / 0.5257 |
| `S=50` Within-Cond EOL $\rho_{\text{DQ}}$ (`14` conds $\ge 5$) | 0.2409 | **0.4110** | 0.3852 | 0.3318 |
| `S=100` Within-Cond EOL $\rho_{\text{DQ}}$ (`14` conds $\ge 5$) | 0.3361 | 0.4061 | **0.4319** | 0.3516 |
| `S=100` Early-Similar 802 Pairs Acc (`DQ`) | **54.61%** | 53.49% | 52.99% | 53.37% |

Analytical $R^*$ (`P1`) and its ordered 3-window path (`P2`) clearly strengthen **within-condition medium-horizon ($h=500$) and late ($S=50/100$) implied-EOL ranking** ($\rho \approx 0.41$–$0.43$ vs `P0` $0.24$–$0.34$), yet fail to improve early-similar pair accuracy (`52.99%–55.74%` vs `50.50%–54.61%`) or cross-condition trajectory error (`MSE`/`MAPE`).

---

## 4. Pre-Registered Verdict

> **DECISION: NEITHER `P1` NOR `P2` PASSES CROSS-AGING-CONDITION INCREMENTAL VALUE ACCEPTANCE.**
>
> Under the pre-registered criteria:
> - **`P1 vs P0` (Analytical $R^*$ State Value)**: Global cross-condition `CellChg MSE` is **essentially unchanged (`-0.05%`, 95% CI `[-12.09%, +9.48%]`, `P(>0)=50.46%`)**, while `PtChg MSE` (`-11.85%`), `PtMAPE` (`-3.61%`), `MacroDS` (`0.0009049 -> 0.0010883`), and `RC (DQ) CellChg` (`0.0010482 -> 0.0011123`) **all regress** due to extreme impedance shift in unseen conditions (`SNL -100.6%`, `CALCE -63.6%`, `HUST -15.3%`).
> - **`P2 vs P1` (Ordered Path Value)**: Adding 3-relative-window evolution path yields **no meaningful gain (`+0.26% CellChg MSE`, 95% CI `[-3.88%, +4.91%]`, `P(>0)=51.09%`; `PtChg MSE -0.41%`; `MacroDS` further regresses `0.0010883 -> 0.0011831`)**.
>
> **Action**: Per pre-registered rule ("若均未取得增量收益，不再根据边际 EOL 相关性推动新模型"), **do NOT design an independent physical-path Mamba2 branch and do NOT push new deep architectures based on marginal within-condition $h=500$/EOL correlation gains alone.**

---

## 5. Deliverables

- Script: [`run_phase_phy_info.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_info/run_phase_phy_info.py)
- Summary CSV: [`phy_info_summary.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_summary.csv)
- By-Dataset CSV: [`phy_info_by_dataset.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_by_dataset.csv)
- Horizon Decomposition CSV: [`phy_info_horizons.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_horizons.csv)
- EOL Ranking CSV (DQ-Corrected): [`phy_info_eol_ranking.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_eol_ranking.csv)
- Paired Bootstrap CSV: [`phy_info_paired_bootstrap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_paired_bootstrap.csv)
- Audit Receipt JSON: [`phy_info_audit.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_info/phy_info_audit.json)
