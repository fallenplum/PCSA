# Phase 4-2: Initial-State Prior vs Evolving Electrochemical State

> [!NOTE]
> - **Protocol & Sealed Test**: CPU-only (`325.4s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, 64-dim MLP + 36-knot decoder, 400 steps, dual seeds `42/2024`, unified `78`-dim input slot `[30d P-SOH | 24d V1-Initial | 24d V2-Latest]`. Zero Val HP tuning, zero Group `B`/diff/ratio features, zero `B1`/`B3` in LODO.
> - **Mandatory Relative-SOC ICA Disclaimer**: All `ica_pk_h`, `ica_pk_v`, and `ica_entropy` features in this phase are computed on a **relative SOC (0..1) uniform-voltage-bin proxy**, NOT absolute capacity `Ah`. They MUST NOT be claimed as strict physical ICA or as an independent physical degradation mechanism.
> - **Sensitivity Disclaimer**: `EXCL_STANFORD2_RWTH` (excluding `Stanford_2` and `RWTH`, leaving 8 datasets / `429` cells) is reported strictly as a sensitivity check and does NOT replace the primary 10-dataset (`578`-cell) LODO results.

## 1. Executive Adjudication Summary

### Protocol: `Fixed-Column` (`LODO ALL_578`, `ALL_S`)
- **`V1-Initial vs V0`** (Initial-state cycles `1..3` contribution): Cell ChgMSE `+45.63%` (`[+34.44%, +55.38%]`, p+=100.0%); PtMAPE `+22.88%` (`[+15.79%, +30.29%]`, p+=100.0%).
- **`V2-Latest vs V1-Initial`** (Replacing initial state with latest trailing window): Cell ChgMSE `+1.49%` (`[-2.49%, +5.75%]`, p+=75.1%); PtMAPE `+3.36%` (`[+1.36%, +5.50%]`, p+=100.0%).
- **`V3-Initial+Latest vs V1-Initial`** (Conditional increment of adding latest state on top of initial): Cell ChgMSE `+9.67%` (`[+5.74%, +13.37%]`, p+=100.0%); PtMAPE `+7.16%` (`[+4.33%, +9.90%]`, p+=100.0%).
- **`V3-Initial+Latest vs V2-Latest`** (Complementarity of adding initial state on top of latest): Cell ChgMSE `+8.31%` (`[+2.70%, +13.25%]`, p+=99.8%).
- **`V2-Latest vs V0`** (Reference vs Phase 4-1 `A-Voltage/ICA`): Cell ChgMSE `+46.44%` (`[+35.73%, +55.92%]`, p+=100.0%).

### Protocol: `Equal-Energy` (`LODO ALL_578`, `ALL_S`)
- **`V1-Initial vs V0`** (Initial-state cycles `1..3` contribution): Cell ChgMSE `+48.54%` (`[+38.30%, +57.00%]`, p+=100.0%); PtMAPE `+25.71%` (`[+18.57%, +32.31%]`, p+=100.0%).
- **`V2-Latest vs V1-Initial`** (Replacing initial state with latest trailing window): Cell ChgMSE `-0.14%` (`[-3.82%, +3.62%]`, p+=46.8%); PtMAPE `+1.20%` (`[-0.87%, +3.41%]`, p+=87.0%).
- **`V3-Initial+Latest vs V1-Initial`** (Conditional increment of adding latest state on top of initial): Cell ChgMSE `+4.57%` (`[+2.58%, +6.50%]`, p+=100.0%); PtMAPE `+3.63%` (`[+2.12%, +5.19%]`, p+=100.0%).
- **`V3-Initial+Latest vs V2-Latest`** (Complementarity of adding initial state on top of latest): Cell ChgMSE `+4.70%` (`[+0.55%, +8.27%]`, p+=98.5%).
- **`V2-Latest vs V0`** (Reference vs Phase 4-1 `A-Voltage/ICA`): Cell ChgMSE `+48.47%` (`[+38.60%, +56.92%]`, p+=100.0%).

---

## 2. Primary 10-Fold LODO (`ALL_578` & Dataset-Equal `MACRO_10_DS`) + `Val_183`

| Protocol | Arm (`d_act`) | LODO `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10_DS` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |
|---|---|---:|---:|---:|
| Fixed-Column | V0 (`0`) | 6.339% / 5.156% / 0.006426 / 0.004285 | 4.593% / 4.320% / 0.003706 / 0.003161 | 2.440% / 0.000967 |
| Fixed-Column | V1-Initial (`24`) | 4.889% / 3.740% / 0.004346 / 0.002330 | 3.790% / 3.491% / 0.002400 / 0.001910 | 2.398% / 0.000874 |
| Fixed-Column | V2-Latest (`24`) | 4.724% / 3.583% / 0.004205 / 0.002295 | 3.507% / 3.269% / 0.002228 / 0.001793 | 2.341% / 0.000853 |
| Fixed-Column | V3-Initial+Latest (`48`) | 4.538% / 3.593% / 0.003575 / 0.002105 | 3.567% / 3.346% / 0.002092 / 0.001759 | 2.379% / 0.000857 |
| Equal-Energy | V0 (`0`) | 6.339% / 5.156% / 0.006426 / 0.004285 | 4.593% / 4.320% / 0.003706 / 0.003161 | 2.440% / 0.000967 |
| Equal-Energy | V1-Initial (`24`) | 4.710% / 3.696% / 0.003815 / 0.002205 | 3.746% / 3.500% / 0.002286 / 0.001930 | 2.384% / 0.000863 |
| Equal-Energy | V2-Latest (`24`) | 4.653% / 3.578% / 0.003895 / 0.002208 | 3.529% / 3.305% / 0.002164 / 0.001793 | 2.321% / 0.000839 |
| Equal-Energy | V3-Initial+Latest (`48`) | 4.538% / 3.593% / 0.003575 / 0.002105 | 3.567% / 3.346% / 0.002092 / 0.001759 | 2.379% / 0.000857 |

### Per-Prefix Breakdown (`LODO ALL_578`, `Equal-Energy` vs `Fixed-Column`)

| Protocol | Arm | `S=10` CellChgMSE (PtMAPE) | `S=25` CellChgMSE (PtMAPE) | `S=50` CellChgMSE (PtMAPE) | `S=100` CellChgMSE (PtMAPE) |
|---|---|---:|---:|---:|---:|
| Fixed-Column | V0 | 0.005041 (6.60%) | 0.004385 (6.31%) | 0.004094 (6.20%) | 0.003632 (6.21%) |
| Fixed-Column | V1-Initial | 0.002329 (4.84%) | 0.002310 (4.85%) | 0.002279 (4.83%) | 0.002397 (5.05%) |
| Fixed-Column | V2-Latest | 0.002296 (4.66%) | 0.002253 (4.64%) | 0.002232 (4.66%) | 0.002400 (4.97%) |
| Fixed-Column | V3-Initial+Latest | 0.002036 (4.41%) | 0.002085 (4.44%) | 0.002063 (4.49%) | 0.002232 (4.83%) |
| Equal-Energy | V0 | 0.005041 (6.60%) | 0.004385 (6.31%) | 0.004094 (6.20%) | 0.003632 (6.21%) |
| Equal-Energy | V1-Initial | 0.002174 (4.64%) | 0.002188 (4.66%) | 0.002174 (4.67%) | 0.002283 (4.89%) |
| Equal-Energy | V2-Latest | 0.002222 (4.62%) | 0.002187 (4.58%) | 0.002147 (4.58%) | 0.002278 (4.85%) |
| Equal-Energy | V3-Initial+Latest | 0.002036 (4.41%) | 0.002085 (4.44%) | 0.002063 (4.49%) | 0.002232 (4.83%) |

### Per-Prefix Paired Bootstrap (`LODO ALL_578`, `Cell ChgMSE` Rel Imp %)

| Protocol | `S` | `V1 vs V0` (95% CI) | `V2 vs V1` (95% CI) | `V3 vs V1` (95% CI) | `V3 vs V2` (95% CI) |
|---|---:|---:|---:|---:|---:|
| Fixed-Column | `10` | `+53.80%` (`[+45.02%, +61.08%]`, p+=100.0%) | `+1.41%` (`[-2.34%, +5.11%]`, p+=77.7%) | `+12.58%` (`[+7.45%, +17.47%]`, p+=100.0%) | `+11.34%` (`[+5.82%, +16.38%]`, p+=100.0%) |
| Fixed-Column | `25` | `+47.31%` (`[+36.38%, +56.78%]`, p+=100.0%) | `+2.48%` (`[-1.76%, +7.10%]`, p+=86.2%) | `+9.75%` (`[+5.15%, +14.07%]`, p+=100.0%) | `+7.45%` (`[+0.51%, +13.54%]`, p+=98.0%) |
| Fixed-Column | `50` | `+44.33%` (`[+31.65%, +55.34%]`, p+=100.0%) | `+2.07%` (`[-3.00%, +7.32%]`, p+=76.9%) | `+9.49%` (`[+5.38%, +13.10%]`, p+=100.0%) | `+7.57%` (`[+1.03%, +13.26%]`, p+=98.9%) |
| Fixed-Column | `100` | `+34.01%` (`[+19.75%, +47.27%]`, p+=100.0%) | `-0.14%` (`[-4.38%, +4.43%]`, p+=45.2%) | `+6.87%` (`[+3.12%, +10.22%]`, p+=100.0%) | `+7.00%` (`[+2.06%, +11.52%]`, p+=99.7%) |
| Equal-Energy | `10` | `+56.87%` (`[+48.95%, +63.05%]`, p+=100.0%) | `-2.21%` (`[-5.87%, +1.52%]`, p+=12.0%) | `+6.36%` (`[+3.85%, +8.82%]`, p+=100.0%) | `+8.38%` (`[+4.74%, +11.74%]`, p+=100.0%) |
| Equal-Energy | `25` | `+50.11%` (`[+39.91%, +58.38%]`, p+=100.0%) | `+0.01%` (`[-3.84%, +3.91%]`, p+=50.0%) | `+4.69%` (`[+1.24%, +7.67%]`, p+=99.5%) | `+4.67%` (`[-0.45%, +9.03%]`, p+=96.4%) |
| Equal-Energy | `50` | `+46.91%` (`[+35.11%, +56.92%]`, p+=100.0%) | `+1.25%` (`[-3.56%, +6.19%]`, p+=68.6%) | `+5.09%` (`[+3.03%, +7.11%]`, p+=100.0%) | `+3.89%` (`[-1.24%, +8.34%]`, p+=93.6%) |
| Equal-Energy | `100` | `+37.13%` (`[+23.88%, +49.07%]`, p+=100.0%) | `+0.24%` (`[-3.99%, +4.76%]`, p+=53.4%) | `+2.24%` (`[-0.28%, +4.79%]`, p+=95.7%) | `+2.01%` (`[-2.26%, +5.67%]`, p+=83.2%) |

### Sensitivity Check: `EXCL_STANFORD2_RWTH` (8 Datasets / `429` Cells — Strictly Sensitivity Only)

| Protocol | Arm | `EXCL_STANFORD2_RWTH` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_8` PtChgMSE / CellChgMSE | `V1 vs V0` CellChgMSE (95% CI) | `V2 vs V1` CellChgMSE (95% CI) |
|---|---|---:|---:|---:|---:|
| Fixed-Column | V0 | 5.789% / 4.183% / 0.005859 / 0.003111 | 0.002714 / 0.002198 | — | — |
| Fixed-Column | V1-Initial | 5.292% / 3.918% / 0.005099 / 0.002676 | 0.002704 / 0.002103 | `+13.99%` (`[+7.21%, +20.30%]`, p+=100.0%) | — |
| Fixed-Column | V2-Latest | 5.092% / 3.733% / 0.004906 / 0.002623 | 0.002481 / 0.001957 | — | `+1.99%` (`[-2.62%, +6.83%]`, p+=77.3%) |
| Fixed-Column | V3-Initial+Latest | 4.869% / 3.727% / 0.004144 / 0.002373 | 0.002324 / 0.001911 | — | — |
| Equal-Energy | V0 | 5.789% / 4.183% / 0.005859 / 0.003111 | 0.002714 / 0.002198 | — | — |
| Equal-Energy | V1-Initial | 5.054% / 3.827% / 0.004431 / 0.002494 | 0.002552 / 0.002111 | `+19.83%` (`[+11.95%, +26.70%]`, p+=100.0%) | — |
| Equal-Energy | V2-Latest | 4.999% / 3.710% / 0.004523 / 0.002505 | 0.002396 / 0.001947 | — | `-0.45%` (`[-4.82%, +3.98%]`, p+=40.6%) |
| Equal-Energy | V3-Initial+Latest | 4.869% / 3.727% / 0.004144 / 0.002373 | 0.002324 / 0.001911 | — | — |

---

## 3. Per-Dataset LODO Breakdown (`ALL_S`, `Equal-Energy` Protocol)

> Note: `RWTH` (`N=48, C=1`) and `UL_PUR` (`N=2, C=1`) have 1 aging-condition cluster in train, so cluster bootstrap CIs are `NaN` (`INSUFFICIENT_CLUSTERS_N1`).

| Dataset (`N`) | `V0` CellChgMSE | `V1-Initial` CellChgMSE | `V2-Latest` CellChgMSE | `V3-Init+Lat` CellChgMSE | `V1 vs V0` (95% CI) | `V2 vs V1` (95% CI) | `V3 vs V1` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CALCE (`5`) | 0.000701 | 0.003096 | 0.002517 | 0.002661 | `-341.62%` (`[-497.45%, -50.80%]`, p+=0.0%) | `+18.71%` (`[+17.68%, +26.34%]`, p+=100.0%) | `+14.05%` (`[+6.56%, +15.06%]`, p+=100.0%) |
| HUST (`44`) | 0.004934 | 0.005097 | 0.003972 | 0.004126 | `-3.29%` (`[-21.59%, +12.79%]`, p+=35.7%) | `+22.06%` (`[+16.43%, +26.91%]`, p+=100.0%) | `+19.05%` (`[+15.78%, +22.00%]`, p+=100.0%) |
| ISU_ILCC (`142`) | 0.005108 | 0.004010 | 0.004334 | 0.003934 | `+21.48%` (`[+9.97%, +30.43%]`, p+=100.0%) | `-8.07%` (`[-12.89%, -2.69%]`, p+=0.1%) | `+1.91%` (`[-0.05%, +3.83%]`, p+=97.2%) |
| MATR (`103`) | 0.001910 | 0.001285 | 0.001506 | 0.001370 | `+32.72%` (`[+19.82%, +43.30%]`, p+=100.0%) | `-17.21%` (`[-28.04%, -8.05%]`, p+=0.0%) | `-6.59%` (`[-10.84%, -1.85%]`, p+=0.3%) |
| MICH (`30`) | 0.001048 | 0.001019 | 0.000920 | 0.000920 | `+2.76%` (`[-4.41%, +7.14%]`, p+=73.9%) | `+9.70%` (`[+0.90%, +15.12%]`, p+=100.0%) | `+9.75%` (`[+2.62%, +14.94%]`, p+=100.0%) |
| RWTH (`48`) | 0.005173 | 0.000728 | 0.000680 | 0.000657 | `+85.92%` (`N_clust=1, NaN CI`) | `+6.69%` (`N_clust=1, NaN CI`) | `+9.79%` (`N_clust=1, NaN CI`) |
| SNL (`34`) | 0.002848 | 0.001452 | 0.001639 | 0.001216 | `+49.03%` (`[+30.07%, +59.63%]`, p+=100.0%) | `-12.90%` (`[-34.09%, +2.32%]`, p+=5.2%) | `+16.26%` (`[+9.37%, +24.25%]`, p+=100.0%) |
| Stanford_2 (`101`) | 0.008852 | 0.001681 | 0.001674 | 0.001652 | `+81.01%` (`[+77.72%, +83.46%]`, p+=100.0%) | `+0.43%` (`[-5.15%, +6.11%]`, p+=57.1%) | `+1.74%` (`[-2.06%, +5.44%]`, p+=81.5%) |
| Tongji (`69`) | 0.000920 | 0.000695 | 0.000479 | 0.000784 | `+24.44%` (`[-23.05%, +50.50%]`, p+=77.0%) | `+31.09%` (`[+6.52%, +45.38%]`, p+=98.9%) | `-12.70%` (`[-22.43%, -2.68%]`, p+=0.9%) |
| UL_PUR (`2`) | 0.000116 | 0.000233 | 0.000208 | 0.000276 | `-99.76%` (`N_clust=1, NaN CI`) | `+10.65%` (`N_clust=1, NaN CI`) | `-18.67%` (`N_clust=1, NaN CI`) |

---

## 4. Empirical Feature Block Energy Check (`78`-Dim Input Slot)

| Scope | Protocol | Arm (`d_act`) | `init_24d` | `latest_24d` | `curve_act` (Theo) | `curve_inact` | `static_4d` | `soh_dyn_22d` | `total_78d` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 1.000 | 1.000 | 3.000 |
| Val_183 (VAL_183) | Fixed-Column | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 0.983 | 0.814 | 5.515 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | V1-Initial (`24`) | 0.500 | 0.000 | 0.500 (0.50) | 0.0 | 1.000 | 1.000 | 3.500 |
| Val_183 (VAL_183) | Fixed-Column | V1-Initial (`24`) | 0.541 | 0.000 | 0.541 (0.50) | 0.0 | 0.983 | 0.814 | 6.055 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | V2-Latest (`24`) | 0.000 | 0.500 | 0.500 (0.50) | 0.0 | 1.000 | 1.000 | 3.500 |
| Val_183 (VAL_183) | Fixed-Column | V2-Latest (`24`) | 0.000 | 0.511 | 0.511 (0.50) | 0.0 | 0.983 | 0.814 | 6.026 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | V3-Initial+Latest (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 1.000 | 1.000 | 4.000 |
| Val_183 (VAL_183) | Fixed-Column | V3-Initial+Latest (`48`) | 0.541 | 0.511 | 1.052 (1.00) | 0.0 | 0.983 | 0.814 | 6.566 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 1.000 | 1.000 | 3.000 |
| Val_183 (VAL_183) | Equal-Energy | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 0.983 | 0.814 | 5.515 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | V1-Initial (`24`) | 1.000 | 0.000 | 1.000 (1.00) | 0.0 | 1.000 | 1.000 | 4.000 |
| Val_183 (VAL_183) | Equal-Energy | V1-Initial (`24`) | 1.081 | 0.000 | 1.081 (1.00) | 0.0 | 0.983 | 0.814 | 6.596 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | V2-Latest (`24`) | 0.000 | 1.000 | 1.000 (1.00) | 0.0 | 1.000 | 1.000 | 4.000 |
| Val_183 (VAL_183) | Equal-Energy | V2-Latest (`24`) | 0.000 | 1.022 | 1.022 (1.00) | 0.0 | 0.983 | 0.814 | 6.537 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | V3-Initial+Latest (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 1.000 | 1.000 | 4.000 |
| Val_183 (VAL_183) | Equal-Energy | V3-Initial+Latest (`48`) | 0.541 | 0.511 | 1.052 (1.00) | 0.0 | 0.983 | 0.814 | 6.566 |
| LODO_TargetFold (CALCE) | Fixed-Column | V1-Initial (`24`) | 0.162 | 0.000 | 0.162 (0.50) | 0.0 | 0.199 | 0.493 | 1.205 |
| LODO_TargetFold (CALCE) | Fixed-Column | V2-Latest (`24`) | 0.000 | 0.161 | 0.161 (0.50) | 0.0 | 0.199 | 0.493 | 1.203 |
| LODO_TargetFold (CALCE) | Fixed-Column | V3-Initial+Latest (`48`) | 0.162 | 0.161 | 0.323 (1.00) | 0.0 | 0.199 | 0.493 | 1.366 |
| LODO_TargetFold (CALCE) | Equal-Energy | V1-Initial (`24`) | 0.325 | 0.000 | 0.325 (1.00) | 0.0 | 0.199 | 0.493 | 1.368 |
| LODO_TargetFold (CALCE) | Equal-Energy | V2-Latest (`24`) | 0.000 | 0.321 | 0.321 (1.00) | 0.0 | 0.199 | 0.493 | 1.364 |
| LODO_TargetFold (CALCE) | Equal-Energy | V3-Initial+Latest (`48`) | 0.162 | 0.161 | 0.323 (1.00) | 0.0 | 0.199 | 0.493 | 1.366 |
| LODO_TargetFold (Tongji) | Fixed-Column | V1-Initial (`24`) | 0.424 | 0.000 | 0.424 (0.50) | 0.0 | 1.019 | 24.943 | 27.354 |
| LODO_TargetFold (Tongji) | Fixed-Column | V2-Latest (`24`) | 0.000 | 0.407 | 0.407 (0.50) | 0.0 | 1.019 | 24.943 | 27.337 |
| LODO_TargetFold (Tongji) | Fixed-Column | V3-Initial+Latest (`48`) | 0.424 | 0.407 | 0.831 (1.00) | 0.0 | 1.019 | 24.943 | 27.761 |
| LODO_TargetFold (Tongji) | Equal-Energy | V1-Initial (`24`) | 0.848 | 0.000 | 0.848 (1.00) | 0.0 | 1.019 | 24.943 | 27.778 |
| LODO_TargetFold (Tongji) | Equal-Energy | V2-Latest (`24`) | 0.000 | 0.815 | 0.815 (1.00) | 0.0 | 1.019 | 24.943 | 27.744 |
| LODO_TargetFold (Tongji) | Equal-Energy | V3-Initial+Latest (`48`) | 0.424 | 0.407 | 0.831 (1.00) | 0.0 | 1.019 | 24.943 | 27.761 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 1.407 | 4.007 | 6.105 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | V1-Initial (`24`) | 0.810 | 0.000 | 0.810 (0.50) | 0.0 | 1.407 | 4.007 | 6.915 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | V2-Latest (`24`) | 0.000 | 0.744 | 0.744 (0.50) | 0.0 | 1.407 | 4.007 | 6.849 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | V3-Initial+Latest (`48`) | 0.810 | 0.744 | 1.554 (1.00) | 0.0 | 1.407 | 4.007 | 7.659 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | V0 (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 1.407 | 4.007 | 6.105 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | V1-Initial (`24`) | 1.619 | 0.000 | 1.619 (1.00) | 0.0 | 1.407 | 4.007 | 7.724 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | V2-Latest (`24`) | 0.000 | 1.489 | 1.489 (1.00) | 0.0 | 1.407 | 4.007 | 7.594 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | V3-Initial+Latest (`48`) | 0.810 | 0.744 | 1.554 (1.00) | 0.0 | 1.407 | 4.007 | 7.659 |

---

## 5. Dataset-ID Proxy Risk vs Degradation Predictive Value

### 5.1 Dataset-ID Classification Accuracy & Macro-F1 (Train-Only Imputation/Scaling per CV Fold)

| Feature Block (`d`) | `Cell_Stratified_5Fold_9DS` LogReg Acc / F1 | `Cell_Stratified_5Fold_9DS` RBF-SVC Acc / F1 | `Cell_LOO_10DS` LogReg Acc / F1 | `Cluster_Group_5Fold_8DS` LogReg Acc / F1 |
|---|---:|---:|---:|---:|
| Static_4d (`4`) | 95.8% / 82.0% | 96.7% / 94.0% | 95.5% / 73.7% | 92.8% / 76.7% |
| SOH_Dyn_22d_S100 (`22`) | 95.8% / 84.5% | 96.2% / 84.4% | 94.8% / 75.0% | 93.2% / 79.7% |
| P_SOH_30d_S100 (`30`) | 98.8% / 91.5% | 97.7% / 86.6% | 98.4% / 88.7% | 96.2% / 85.9% |
| V1_Initial_24d (`24`) | 99.1% / 97.7% | 97.0% / 85.6% | 98.8% / 87.7% | 92.0% / 77.8% |
| V1_VoltOnly_18d (`18`) | 98.1% / 90.7% | 97.6% / 86.3% | 97.8% / 81.4% | 95.1% / 80.8% |
| V1_ICAOnly_6d (`6`) | 82.6% / 64.1% | 80.0% / 60.0% | 84.8% / 61.7% | 77.1% / 52.0% |
| V2_Latest_24d_S10 (`24`) | 98.4% / 93.6% | 97.6% / 86.5% | 98.1% / 84.1% | 92.0% / 77.6% |
| V2_Latest_24d_S50 (`24`) | 98.6% / 94.0% | 97.4% / 86.2% | 98.3% / 84.3% | 93.2% / 78.6% |
| V2_Latest_24d_S100 (`24`) | 98.3% / 93.4% | 97.2% / 86.0% | 97.6% / 83.3% | 94.9% / 80.8% |
| V3_InitLatest_48d_S100 (`48`) | 99.5% / 99.3% | 97.6% / 86.4% | 99.1% / 89.1% | 95.3% / 81.8% |

### 5.2 Between-Dataset Bias vs Within-Dataset Tracking Decomposition (`LODO_S100` & `LODO_S10`)

| `S` | Protocol | Arm | Mean Within-DS Spearman $\rho$ | Between-Dataset Bias MSE | Within-Dataset Demeaned MSE | Info |
|---|---|---|---:|---:|---:|---|
| LODO_S100 | Fixed-Column | V0 | 0.5814 | 0.001235 | 0.001137 | total_mean_delta_mse=0.0023725;between_share_pct=52.1 |
| LODO_S100 | Fixed-Column | V1-Initial | 0.4471 | 0.000160 | 0.000963 | total_mean_delta_mse=0.0011230;between_share_pct=14.3 |
| LODO_S100 | Fixed-Column | V2-Latest | 0.5470 | 0.000135 | 0.000924 | total_mean_delta_mse=0.0010599;between_share_pct=12.8 |
| LODO_S100 | Fixed-Column | V3-Initial+Latest | 0.4949 | 0.000061 | 0.000780 | total_mean_delta_mse=0.0008406;between_share_pct=7.2 |
| LODO_S100 | Equal-Energy | V0 | 0.5814 | 0.001235 | 0.001137 | total_mean_delta_mse=0.0023725;between_share_pct=52.1 |
| LODO_S100 | Equal-Energy | V1-Initial | 0.4324 | 0.000118 | 0.000781 | total_mean_delta_mse=0.0008996;between_share_pct=13.1 |
| LODO_S100 | Equal-Energy | V2-Latest | 0.5345 | 0.000096 | 0.000783 | total_mean_delta_mse=0.0008783;between_share_pct=10.9 |
| LODO_S100 | Equal-Energy | V3-Initial+Latest | 0.4949 | 0.000061 | 0.000780 | total_mean_delta_mse=0.0008406;between_share_pct=7.2 |
| LODO_S10 | Fixed-Column | V0 | 0.2781 | 0.002246 | 0.001190 | total_mean_delta_mse=0.0034361;between_share_pct=65.4 |
| LODO_S10 | Fixed-Column | V1-Initial | 0.3871 | 0.000258 | 0.000785 | total_mean_delta_mse=0.0010438;between_share_pct=24.8 |
| LODO_S10 | Fixed-Column | V2-Latest | 0.3405 | 0.000240 | 0.000762 | total_mean_delta_mse=0.0010022;between_share_pct=24.0 |
| LODO_S10 | Fixed-Column | V3-Initial+Latest | 0.3700 | 0.000123 | 0.000583 | total_mean_delta_mse=0.0007056;between_share_pct=17.4 |
| LODO_S10 | Equal-Energy | V0 | 0.2781 | 0.002246 | 0.001190 | total_mean_delta_mse=0.0034361;between_share_pct=65.4 |
| LODO_S10 | Equal-Energy | V1-Initial | 0.3919 | 0.000201 | 0.000612 | total_mean_delta_mse=0.0008134;between_share_pct=24.7 |
| LODO_S10 | Equal-Energy | V2-Latest | 0.3409 | 0.000195 | 0.000635 | total_mean_delta_mse=0.0008303;between_share_pct=23.5 |
| LODO_S10 | Equal-Energy | V3-Initial+Latest | 0.3700 | 0.000123 | 0.000583 | total_mean_delta_mse=0.0007056;between_share_pct=17.4 |

---

## 6. `CALCE` & `Tongji` Negative-Transfer Physical Audit

### 6.1 `CALCE` — Top Z-Score Features (`V2-Latest S=100` & `V1-Initial Cyc 1..3`)

| View | Feature | Target Mean (Std) | Train-Fold Mean (Std) | `mean_z` | `mean_|z|` | `max_|z|` |
|---|---|---:|---:|---:|---:|---:|
| V2-Latest_S100 | `latest_chg_v_q10` | 3.8202 (0.0136) | 3.6297 (0.2054) | +0.93 | 0.93 | 1.01 |
| V2-Latest_S100 | `latest_chg_v_q30` | 3.9180 (0.0135) | 3.7393 (0.2077) | +0.86 | 0.86 | 0.94 |
| V2-Latest_S100 | `latest_dis_v_q70` | 3.6290 (0.0241) | 3.3979 (0.2729) | +0.85 | 0.85 | 0.98 |
| V2-Latest_S100 | `latest_chg_v_mean` | 3.9877 (0.0121) | 3.8077 (0.2352) | +0.77 | 0.77 | 0.83 |
| V2-Latest_S100 | `latest_dis_v_q50` | 3.6987 (0.0190) | 3.4951 (0.2769) | +0.74 | 0.74 | 0.84 |
| V2-Latest_S100 | `latest_dis_v_mean` | 3.7234 (0.0171) | 3.5079 (0.3020) | +0.71 | 0.71 | 0.80 |
| V2-Latest_S100 | `latest_chg_v_q50` | 3.9890 (0.0210) | 3.8277 (0.2279) | +0.71 | 0.71 | 0.81 |
| V2-Latest_S100 | `latest_chg_v_q70` | 4.1052 (0.0324) | 3.9292 (0.2636) | +0.67 | 0.67 | 0.80 |
| V1-Initial_Cyc1_3 | `init_chg_v_q10` | 3.8219 (0.0186) | 3.6323 (0.2054) | +0.92 | 0.92 | 1.05 |
| V1-Initial_Cyc1_3 | `init_chg_v_q30` | 3.9203 (0.0173) | 3.7363 (0.2052) | +0.90 | 0.90 | 1.02 |
| V1-Initial_Cyc1_3 | `init_dis_v_q70` | 3.6306 (0.0276) | 3.4121 (0.2638) | +0.83 | 0.83 | 0.99 |
| V1-Initial_Cyc1_3 | `init_chg_v_mean` | 3.9865 (0.0171) | 3.8082 (0.2332) | +0.76 | 0.76 | 0.86 |
| V1-Initial_Cyc1_3 | `init_chg_v_q50` | 3.9833 (0.0257) | 3.8220 (0.2231) | +0.72 | 0.72 | 0.87 |
| V1-Initial_Cyc1_3 | `init_dis_v_q50` | 3.6986 (0.0212) | 3.5043 (0.2710) | +0.72 | 0.72 | 0.84 |
| V1-Initial_Cyc1_3 | `init_dis_v_mean` | 3.7258 (0.0252) | 3.5150 (0.2951) | +0.71 | 0.71 | 0.85 |
| V1-Initial_Cyc1_3 | `init_dis_v_q90` | 3.4981 (0.0802) | 3.2575 (0.3375) | +0.71 | 0.71 | 0.99 |

**`CALCE` Top-5 Extreme / Worst Negative-Transfer Cells (`Equal-Energy ALL_S`):**

| Rank / Criterion | Cell | `V1` E | `V2` E | `max_|z|` | `V0` ChgMSE | `V1` ChgMSE | `V2` ChgMSE | `V2-V0` | Detail (`S=100` & top-3 `z`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| TOP5_ENERGY_AND_WORST_MSE#1 | `CALCE_CS2_34.pkl` | 0.350 | 0.348 | 1.33 | 0.00060 | 0.00081 | 0.00062 | +0.00001 | cluster=1;S100_delta_true=-0.0676,v0=-0.0603,v1=-0.0813,v2=-0.0745;top3=dis_v_q70:z=+0.93 | chg_v_q10:z=+0.89 | dis_v_q90:z=+0.86 |
| TOP5_ENERGY_AND_WORST_MSE#2 | `CALCE_CS2_33.pkl` | 0.351 | 0.337 | 1.05 | 0.00062 | 0.00103 | 0.00074 | +0.00012 | cluster=1;S100_delta_true=-0.0672,v0=-0.0662,v1=-0.0860,v2=-0.0799;top3=dis_v_q70:z=+1.01 | dis_v_q90:z=+0.92 | dis_v_q50:z=+0.86 |
| TOP5_ENERGY_AND_WORST_MSE#3 | `CALCE_CX2_16.pkl` | 0.312 | 0.319 | 1.33 | 0.00134 | 0.00734 | 0.00634 | +0.00500 | cluster=3;S100_delta_true=-0.0462,v0=-0.0840,v1=-0.1270,v2=-0.1205;top3=chg_v_q10:z=+0.97 | chg_v_q30:z=+0.89 | dis_v_q70:z=+0.81 |
| TOP5_ENERGY_AND_WORST_MSE#4 | `CALCE_CX2_35.pkl` | 0.300 | 0.307 | 1.33 | 0.00078 | 0.00424 | 0.00350 | +0.00272 | cluster=3;S100_delta_true=-0.0830,v0=-0.0997,v1=-0.1353,v2=-0.1253;top3=chg_v_q10:z=+0.92 | chg_v_q30:z=+0.86 | dis_v_q70:z=+0.82 |
| TOP5_ENERGY_AND_WORST_MSE#5 | `CALCE_CX2_33.pkl` | 0.311 | 0.297 | 1.03 | 0.00016 | 0.00205 | 0.00138 | +0.00122 | cluster=3;S100_delta_true=-0.0700,v0=-0.0730,v1=-0.1018,v2=-0.0922;top3=chg_v_q10:z=+1.00 | chg_v_q30:z=+0.93 | chg_v_mean:z=+0.82 |

**`CALCE` Nearest Training-Domain Mapping (`V2-Latest S=100` 9-Class Probe):**

| Train Dataset | Softmax Prob | Argmax Cells | Centroid L2 Dist | Train True `S100 ΔSOH` | Target True / `V0` / `V1` / `V2` `S100 ΔSOH` |
|---|---:|---:|---:|---:|---:|
| ISU_ILCC | 92.0% | 5.0 | 1.86 | -0.07155 | -0.06680 / -0.07666 / -0.10627 / -0.09848 |
| RWTH | 4.1% | 0.0 | 4.73 | -0.06043 | -0.06680 / -0.07666 / -0.10627 / -0.09848 |
| MICH | 3.6% | 0.0 | 2.97 | -0.04817 | -0.06680 / -0.07666 / -0.10627 / -0.09848 |
| UL_PUR | 0.2% | 0.0 | 3.98 | -0.02409 | -0.06680 / -0.07666 / -0.10627 / -0.09848 |
| SNL | 0.1% | 0.0 | 4.80 | -0.05356 | -0.06680 / -0.07666 / -0.10627 / -0.09848 |

### 6.2 `Tongji` — Top Z-Score Features (`V2-Latest S=100` & `V1-Initial Cyc 1..3`)

| View | Feature | Target Mean (Std) | Train-Fold Mean (Std) | `mean_z` | `mean_|z|` | `max_|z|` |
|---|---|---:|---:|---:|---:|---:|
| V2-Latest_S100 | `latest_dis_dvdq_mid_mean` | 1.1829 (0.1025) | 0.5340 (0.3097) | +2.10 | 2.10 | 3.19 |
| V2-Latest_S100 | `latest_dis_v_iqr` | 0.4576 (0.0193) | 0.2288 (0.1416) | +1.62 | 1.62 | 1.89 |
| V2-Latest_S100 | `latest_chg_dvdq_mid_mean` | 0.8864 (0.0278) | 0.4752 (0.2681) | +1.53 | 1.53 | 1.67 |
| V2-Latest_S100 | `latest_chg_v_iqr` | 0.4304 (0.0138) | 0.2059 (0.1470) | +1.53 | 1.53 | 1.65 |
| V2-Latest_S100 | `latest_chg_ica_pk_v_late` | 4.1188 (0.1708) | 3.8067 (0.2555) | +1.22 | 1.34 | 1.50 |
| V2-Latest_S100 | `latest_dis_ica_pk_v_late` | 3.8647 (0.0966) | 3.4980 (0.2946) | +1.24 | 1.27 | 1.43 |
| V2-Latest_S100 | `latest_chg_v_q70` | 4.1645 (0.0371) | 3.9045 (0.2692) | +0.97 | 0.97 | 1.10 |
| V2-Latest_S100 | `latest_chg_v_q90` | 4.2000 (0.0003) | 3.9604 (0.3550) | +0.67 | 0.67 | 0.68 |
| V1-Initial_Cyc1_3 | `init_dis_dvdq_mid_mean` | 1.0235 (0.0544) | 0.5084 (0.2739) | +1.88 | 1.88 | 2.37 |
| V1-Initial_Cyc1_3 | `init_chg_dvdq_mid_mean` | 0.9452 (0.0470) | 0.4708 (0.2595) | +1.83 | 1.83 | 1.99 |
| V1-Initial_Cyc1_3 | `init_dis_v_iqr` | 0.4577 (0.0152) | 0.2245 (0.1394) | +1.67 | 1.67 | 1.85 |
| V1-Initial_Cyc1_3 | `init_chg_v_iqr` | 0.4306 (0.0165) | 0.2030 (0.1430) | +1.59 | 1.59 | 1.71 |
| V1-Initial_Cyc1_3 | `init_dis_v_q90` | 2.8938 (0.1295) | 3.3093 (0.3256) | -1.28 | 1.28 | 2.47 |
| V1-Initial_Cyc1_3 | `init_chg_ica_pk_v` | 4.0620 (0.2131) | 3.8149 (0.2596) | +0.95 | 1.17 | 1.44 |
| V1-Initial_Cyc1_3 | `init_dis_ica_pk_v` | 3.6885 (0.2476) | 3.5055 (0.2927) | +0.63 | 0.95 | 1.46 |
| V1-Initial_Cyc1_3 | `init_chg_v_q90` | 4.1980 (0.0090) | 3.9616 (0.3504) | +0.67 | 0.67 | 0.68 |

**`Tongji` Top-5 Extreme / Worst Negative-Transfer Cells (`Equal-Energy ALL_S`):**

| Rank / Criterion | Cell | `V1` E | `V2` E | `max_|z|` | `V0` ChgMSE | `V1` ChgMSE | `V2` ChgMSE | `V2-V0` | Detail (`S=100` & top-3 `z`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| TOP5_FEATURE_ENERGY#1 | `Tongji1_CY35-05_1--1.pkl` | 0.969 | 0.958 | 2.11 | 0.00055 | 0.00028 | 0.00040 | -0.00015 | cluster=128;S100_delta_true=-0.0417,v0=-0.0222,v1=-0.0386,v2=-0.0467;top3=dis_dvdq_mid_mean:z=+1.96 | dis_v_iqr:z=+1.90 | chg_dvdq_mid_mean:z=+1.67 |
| TOP5_FEATURE_ENERGY#2 | `Tongji1_CY45-05_1--17.pkl` | 0.915 | 0.955 | 3.19 | 0.00292 | 0.00223 | 0.00181 | -0.00111 | cluster=129;S100_delta_true=-0.0117,v0=-0.0137,v1=-0.0005,v2=-0.0121;top3=dis_dvdq_mid_mean:z=+2.21 | dis_v_iqr:z=+1.71 | chg_dvdq_mid_mean:z=+1.64 |
| TOP5_FEATURE_ENERGY#3 | `Tongji1_CY45-05_1--16.pkl` | 0.934 | 0.947 | 2.64 | 0.00229 | 0.00154 | 0.00119 | -0.00110 | cluster=129;S100_delta_true=-0.0284,v0=-0.0182,v1=-0.0082,v2=-0.0186;top3=dis_dvdq_mid_mean:z=+2.04 | dis_v_iqr:z=+1.72 | chg_dvdq_mid_mean:z=+1.70 |
| TOP5_FEATURE_ENERGY#4 | `Tongji1_CY45-05_1--27.pkl` | 0.919 | 0.939 | 2.53 | 0.00161 | 0.00080 | 0.00064 | -0.00097 | cluster=129;S100_delta_true=-0.0265,v0=-0.0260,v1=-0.0155,v2=-0.0272;top3=dis_dvdq_mid_mean:z=+1.99 | chg_dvdq_mid_mean:z=+1.72 | dis_v_iqr:z=+1.69 |
| TOP5_FEATURE_ENERGY#5 | `Tongji1_CY35-05_1--2.pkl` | 0.954 | 0.935 | 2.35 | 0.00075 | 0.00017 | 0.00019 | -0.00055 | cluster=128;S100_delta_true=-0.0323,v0=-0.0154,v1=-0.0323,v2=-0.0427;top3=dis_dvdq_mid_mean:z=+2.02 | dis_v_iqr:z=+1.87 | chg_v_iqr:z=+1.65 |
| TOP5_WORST_NEG_TRANSFER#6 | `Tongji2_CY35-05_1--1.pkl` | 0.998 | 0.870 | 2.35 | 0.00017 | 0.00047 | 0.00057 | +0.00040 | cluster=131;S100_delta_true=-0.0333,v0=-0.0289,v1=-0.0267,v2=-0.0369;top3=dis_dvdq_mid_mean:z=+2.13 | dis_v_iqr:z=+1.72 | chg_dvdq_mid_mean:z=+1.52 |
| TOP5_WORST_NEG_TRANSFER#7 | `Tongji2_CY35-05_1--2.pkl` | 0.907 | 0.848 | 2.27 | 0.00040 | 0.00048 | 0.00075 | +0.00034 | cluster=131;S100_delta_true=-0.0449,v0=-0.0374,v1=-0.0374,v2=-0.0475;top3=dis_dvdq_mid_mean:z=+1.83 | dis_v_iqr:z=+1.69 | chg_dvdq_mid_mean:z=+1.57 |
| TOP5_WORST_NEG_TRANSFER#8 | `Tongji2_CY35-05_1--3.pkl` | 0.943 | 0.891 | 2.32 | 0.00024 | 0.00046 | 0.00057 | +0.00033 | cluster=131;S100_delta_true=-0.0371,v0=-0.0325,v1=-0.0303,v2=-0.0422;top3=dis_dvdq_mid_mean:z=+2.01 | dis_v_iqr:z=+1.69 | chg_dvdq_mid_mean:z=+1.54 |
| TOP5_WORST_NEG_TRANSFER#9 | `Tongji3_CY25-05_2--1.pkl` | 0.394 | 0.379 | 1.47 | 0.00215 | 0.00268 | 0.00231 | +0.00016 | cluster=134;S100_delta_true=-0.0826,v0=-0.0389,v1=-0.0277,v2=-0.0365;top3=chg_dvdq_mid_mean:z=+1.36 | dis_v_iqr:z=+1.18 | chg_v_iqr:z=+1.12 |
| TOP5_WORST_NEG_TRANSFER#10 | `Tongji2_CY35-05_1--4.pkl` | 0.829 | 0.824 | 2.25 | 0.00025 | 0.00043 | 0.00034 | +0.00009 | cluster=131;S100_delta_true=-0.0373,v0=-0.0322,v1=-0.0242,v2=-0.0332;top3=dis_dvdq_mid_mean:z=+1.96 | dis_v_iqr:z=+1.65 | chg_dvdq_mid_mean:z=+1.55 |

**`Tongji` Nearest Training-Domain Mapping (`V2-Latest S=100` 9-Class Probe):**

| Train Dataset | Softmax Prob | Argmax Cells | Centroid L2 Dist | Train True `S100 ΔSOH` | Target True / `V0` / `V1` / `V2` `S100 ΔSOH` |
|---|---:|---:|---:|---:|---:|
| SNL | 92.0% | 69.0 | 3.24 | -0.05356 | -0.04032 / -0.03012 / -0.02315 / -0.03522 |
| ISU_ILCC | 3.5% | 0.0 | 4.92 | -0.07155 | -0.04032 / -0.03012 / -0.02315 / -0.03522 |
| UL_PUR | 2.0% | 0.0 | 2.23 | -0.02409 | -0.04032 / -0.03012 / -0.02315 / -0.03522 |
| MICH | 1.1% | 0.0 | 3.73 | -0.04817 | -0.04032 / -0.03012 / -0.02315 / -0.03522 |
| Stanford_2 | 1.0% | 0.0 | 3.81 | -0.05938 | -0.04032 / -0.03012 / -0.02315 / -0.03522 |

---

## 7. Methodological Interpretation & Root-Cause Synthesis

1. **Primary Attribution (Initial Prior Dominates Cell-Weighted LODO, Both Blocks Complementary)**: Under `Equal-Energy` on primary `LODO ALL_578`, `V1-Initial` (cycles `1..3` only) captures `+48.54%` Cell ChgMSE gain over `V0` (`0.004285 -> 0.002205`), nearly identical to `V2-Latest` (`0.002208`, `V2 vs V1 = -0.14%`). However, on dataset-equal `MACRO_10_DS` (`0.001793` vs `0.001930`) and individual evolving domains (`Tongji +31.09%`, `HUST +22.06%`, `CALCE +18.71%`, `MICH +9.70%`), `V2-Latest` outperforms `V1-Initial`, and combining both (`V3-Initial+Latest`) yields a statistically significant conditional gain over BOTH `V1` (`+4.57%` `[+2.58%, +6.50%]`) and `V2` (`+4.70%` `[+0.55%, +8.27%]`), strongest at early `S=10` and vanishing by `S=100` (`+2.24%` / `+2.01%`, CIs cross zero).
2. **Dataset-ID Proxy vs Degradation Value**: `V1_Initial_24d` alone classifies 10 datasets at `99.1%` Acc / `97.7%` F1 (`5-Fold 9DS LogReg`) and `92.0%` across unseen aging protocols (`Cluster_Group_5Fold_8DS`). Between/within-domain decomposition shows `V1-Initial` slashes `S=100` between-dataset bias MSE by `90.4%` (`0.001235 -> 0.000118`) and `V3` by `95.1%` (`0.000061`) while raising early `S=10` within-dataset Spearman ρ (`0.2781 -> 0.3919`). Thus `Voltage/ICA` acts primarily as a continuous electrochemical chemistry/voltage-window coordinate for cross-domain regime calibration, supplemented by within-domain tracking at short prefixes (`V1`/`V3`) and late-cycle protocols (`V2`).
3. **Sensitivity Check (`EXCL_STANFORD2_RWTH`)**: Excluding `Stanford_2` and `RWTH` leaves `8` datasets (`429` cells); `V1-Initial vs V0` remains robustly positive (`+19.83%` `[+11.95%, +26.70%]` `Equal-Energy`, `+13.99%` `[+7.21%, +20.30%]` `Fixed-Column`), confirming Phase 4-1's cross-domain gain is not merely a two-dataset artifact.
4. **`CALCE (-261.61%)` & `Tongji (-40.06%)` Negative-Transfer Root Cause**: Phase 4-1's cited `-261.61%` (`CALCE`: `0.000701 -> 0.002535`) and `-40.06%` (`Tongji`: `0.000668 -> 0.000935`) came from `Equal-Energy A-Voltage/ICA` vs `Base` in the `94d` slot. In Phase 4-2 (`78d` slot), `CALCE` reproduces `-259.06%` (`V2-Latest`: `0.000701 -> 0.002517`; `V1-Initial`: `-341.62%`), whereas `Tongji` flips relative to `78d V0` (`0.000920 -> 0.000479`) due to `78d` vs `94d` init sensitivity under Tongji's extreme `soh_dyn_22d_energy = 24.943` (though Tongji still degrades `-12.70%` on `V3 vs V1` and fails on `Tongji2_CY35-05` / `Tongji3_CY25-05` cells). Unlike `SNL`'s `211σ` Group-`B` outlier blowup, `CALCE` (`EmpE=0.321, max|z|=1.33`) and `Tongji` (`EmpE=0.815, max|z|=3.19`) suffer **chemistry/voltage-window mismatch**: `CALCE` (`LCO 4.2V`, `chg_v_q10 z=+0.93`, `S100 true ΔSOH=-0.0668`) maps `92.0% (5/5)` onto steeper `ISU_ILCC` (`-0.0716`, driving over-predicted decay `-0.106 / -0.098`, worst in `CALCE_CX2_16.pkl`), while `Tongji` (`NMC`, `dis_dvdq_mid_mean z=+2.10`, `dis_v_iqr z=+1.62`, `S100 true ΔSOH=-0.0403`) maps `92.0% (69/69)` onto `SNL` (`-0.0536`).
5. **Parity & Scope Nuances**: Phase 4-2 `V0` (`0.004285`) and `V2-Latest[EE]` (`0.002208`) closely match Phase 4-1 `Base` (`0.004308`) and `A-Voltage/ICA[EE]` (`0.002291`) on `LODO ALL_578`. Note `V1-Initial` evaluates the 3 relative-SOC ICA proxy stats on `v_init`'s own `[min, max]` voltage grid whereas `V2-Latest` inherits Phase 4-1's joint `[max(ve[0], vl[0]), min(ve[-1], vl[-1])]` grid; neither represents strict physical `Ah`-based ICA.

