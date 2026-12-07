# Phase 4-3: State-Prior Identification Closure Report

> [!IMPORTANT]
> - **Final CPU Exploratory Audit & Sealed Test**: CPU-only (`607.0s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, 64-dim MLP + 36-knot head, 400 steps, dual seeds `42/2024`, unified `78`-dim input slot. Zero Val HP search, zero `B1`/`B3` in LODO, zero Group `B`/diff/ratio features, Phase 4-2 outputs untouched.
> - **Mandatory Relative-SOC ICA Disclaimer**: All `ica_pk_h`, `ica_pk_v`, and `ica_entropy` values use a **relative SOC (0..1) uniform-voltage-bin proxy**, NOT absolute capacity `Ah`. They are NOT strict physical ICA or an independent degradation mechanism.
> - **Sensitivity Disclaimer**: `EXCL_STANFORD2_RWTH` (8 datasets / `429` cells) is strictly a sensitivity check and never replaces primary 10-dataset (`578`-cell) LODO.

## 1. Executive Adjudication — Branch 2 (Mamba) & Negative Control (`R3 vs R4`)

**Binary Adjudication (`Branch 2 Per-Cycle Voltage/ICA`)**: **YES — R3 robustly outperforms duplicate-control R4 across primary LODO (`ci95_lo > 0`), PtMAPE, and `EXCL_STANFORD2_RWTH` -> Branch 2 Mamba evolution stream warrants causal per-cycle Voltage/ICA summary**

### Protocol: `Fixed-Column` (`LODO ALL_578`, `ALL_S`)
- **`R1 vs R0`** (Initial `1..3` prior vs `P-SOH`): Cell ChgMSE `+45.63%` (`[+34.44%, +55.38%]`, p+=100.0%).
- **`R2 vs R1`** (Latest `S-2..S` vs Initial `1..3` under identical 3-cycle operator): Cell ChgMSE `+3.62%` (`[-0.27%, +7.81%]`, p+=96.6%).
- **`R4 vs R1`** (Pure duplicate-information control `Init+Init` vs `Init`): Cell ChgMSE `+6.87%` (`[+2.83%, +10.67%]`, p+=99.9%).
- **`R3 vs R4`** (**True incremental evolving-state value beyond duplicate control**): Cell ChgMSE `+3.19%` (`[+1.72%, +4.64%]`, p+=100.0%); PtMAPE `+2.90%` (`[+1.58%, +4.20%]`, p+=100.0%); PtChgMSE `+4.43%` (`[+2.32%, +6.39%]`, p+=100.0%); Sensitivity `EXCL_STANFORD2_RWTH` Cell ChgMSE `+3.88%` (`[+2.23%, +5.40%]`, p+=100.0%).

### Protocol: `Equal-Energy` (`LODO ALL_578`, `ALL_S`)
- **`R1 vs R0`** (Initial `1..3` prior vs `P-SOH`): Cell ChgMSE `+48.54%` (`[+38.30%, +57.00%]`, p+=100.0%).
- **`R2 vs R1`** (Latest `S-2..S` vs Initial `1..3` under identical 3-cycle operator): Cell ChgMSE `+2.58%` (`[-0.99%, +6.24%]`, p+=92.0%).
- **`R4 vs R1`** (Pure duplicate-information control `Init+Init` vs `Init`): Cell ChgMSE `+1.61%` (`[-0.91%, +3.94%]`, p+=90.2%).
- **`R3 vs R4`** (**True incremental evolving-state value beyond duplicate control**): Cell ChgMSE `+3.19%` (`[+1.72%, +4.64%]`, p+=100.0%); PtMAPE `+2.90%` (`[+1.58%, +4.20%]`, p+=100.0%); PtChgMSE `+4.43%` (`[+2.32%, +6.39%]`, p+=100.0%); Sensitivity `EXCL_STANFORD2_RWTH` Cell ChgMSE `+3.88%` (`[+2.23%, +5.40%]`, p+=100.0%).

---

## 2. Full `R0..R4` Performance Matrix (`LODO ALL_578`, `MACRO_10_DS`, `EXCL_STANFORD2_RWTH`, `VAL_183`)

| Protocol | Arm (`d_act`) | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |
|---|---|---:|---:|---:|---:|
| Fixed-Column | `R0` P-SOH (`0`) | 6.339% / 5.156% / 0.006426 / 0.004285 | 4.593% / 0.003161 | 5.789% / 0.003111 | 2.440% / 0.000967 |
| Fixed-Column | `R1` Initial (1..3) (`24`) | 4.889% / 3.740% / 0.004346 / 0.002330 | 3.790% / 0.001910 | 5.292% / 0.002676 | 2.398% / 0.000874 |
| Fixed-Column | `R2` Latest (S-2..S) (`24`) | 4.676% / 3.548% / 0.004107 / 0.002246 | 3.490% / 0.001769 | 5.062% / 0.002581 | 2.331% / 0.000853 |
| Fixed-Column | `R3` Initial + Latest (`48`) | 4.526% / 3.606% / 0.003517 / 0.002101 | 3.590% / 0.001762 | 4.845% / 0.002351 | 2.363% / 0.000854 |
| Fixed-Column | `R4` Initial + Initial (NegCtrl) (`48`) | 4.661% / 3.722% / 0.003680 / 0.002170 | 3.699% / 0.001834 | 4.998% / 0.002446 | 2.409% / 0.000869 |
| Equal-Energy | `R0` P-SOH (`0`) | 6.339% / 5.156% / 0.006426 / 0.004285 | 4.593% / 0.003161 | 5.789% / 0.003111 | 2.440% / 0.000967 |
| Equal-Energy | `R1` Initial (1..3) (`24`) | 4.710% / 3.696% / 0.003815 / 0.002205 | 3.746% / 0.001930 | 5.054% / 0.002494 | 2.384% / 0.000863 |
| Equal-Energy | `R2` Latest (S-2..S) (`24`) | 4.587% / 3.545% / 0.003747 / 0.002148 | 3.512% / 0.001759 | 4.940% / 0.002443 | 2.316% / 0.000840 |
| Equal-Energy | `R3` Initial + Latest (`48`) | 4.526% / 3.606% / 0.003517 / 0.002101 | 3.590% / 0.001762 | 4.845% / 0.002351 | 2.363% / 0.000854 |
| Equal-Energy | `R4` Initial + Initial (NegCtrl) (`48`) | 4.661% / 3.722% / 0.003680 / 0.002170 | 3.699% / 0.001834 | 4.998% / 0.002446 | 2.409% / 0.000869 |

**Historical Phase 4-2 Read-Only Reference (`ALL_S`, 2-Seed Mean)**:

| Scope | Protocol | Arm | PtMAPE | CellMAPE | PtChgMSE | CellChgMSE |
|---|---|---|---:|---:|---:|---:|
| LODO_ALL_578 | Fixed-Column | `V0` | 6.339% | 5.156% | 0.006426 | 0.004285 |
| LODO_MACRO | Fixed-Column | `V0` | 4.593% | 4.320% | 0.003706 | 0.003161 |
| VAL_183 | Fixed-Column | `V0` | 2.440% | 2.294% | 0.001017 | 0.000967 |
| LODO_ALL_578 | Fixed-Column | `V1-Initial` | 4.889% | 3.740% | 0.004346 | 0.002330 |
| LODO_MACRO | Fixed-Column | `V1-Initial` | 3.790% | 3.491% | 0.002400 | 0.001910 |
| VAL_183 | Fixed-Column | `V1-Initial` | 2.398% | 2.130% | 0.001009 | 0.000874 |
| LODO_ALL_578 | Fixed-Column | `V2-Latest` | 4.724% | 3.583% | 0.004205 | 0.002295 |
| LODO_MACRO | Fixed-Column | `V2-Latest` | 3.507% | 3.269% | 0.002228 | 0.001793 |
| VAL_183 | Fixed-Column | `V2-Latest` | 2.341% | 2.110% | 0.000949 | 0.000853 |
| LODO_ALL_578 | Fixed-Column | `V3-Initial+Latest` | 4.538% | 3.593% | 0.003575 | 0.002105 |
| LODO_MACRO | Fixed-Column | `V3-Initial+Latest` | 3.567% | 3.346% | 0.002092 | 0.001759 |
| VAL_183 | Fixed-Column | `V3-Initial+Latest` | 2.379% | 2.100% | 0.001015 | 0.000857 |
| LODO_ALL_578 | Equal-Energy | `V0` | 6.339% | 5.156% | 0.006426 | 0.004285 |
| LODO_MACRO | Equal-Energy | `V0` | 4.593% | 4.320% | 0.003706 | 0.003161 |
| VAL_183 | Equal-Energy | `V0` | 2.440% | 2.294% | 0.001017 | 0.000967 |
| LODO_ALL_578 | Equal-Energy | `V1-Initial` | 4.710% | 3.696% | 0.003815 | 0.002205 |
| LODO_MACRO | Equal-Energy | `V1-Initial` | 3.746% | 3.500% | 0.002286 | 0.001930 |
| VAL_183 | Equal-Energy | `V1-Initial` | 2.384% | 2.109% | 0.001007 | 0.000863 |
| LODO_ALL_578 | Equal-Energy | `V2-Latest` | 4.653% | 3.578% | 0.003895 | 0.002208 |
| LODO_MACRO | Equal-Energy | `V2-Latest` | 3.529% | 3.305% | 0.002164 | 0.001793 |
| VAL_183 | Equal-Energy | `V2-Latest` | 2.321% | 2.090% | 0.000935 | 0.000839 |
| LODO_ALL_578 | Equal-Energy | `V3-Initial+Latest` | 4.538% | 3.593% | 0.003575 | 0.002105 |
| LODO_MACRO | Equal-Energy | `V3-Initial+Latest` | 3.567% | 3.346% | 0.002092 | 0.001759 |
| VAL_183 | Equal-Energy | `V3-Initial+Latest` | 2.379% | 2.100% | 0.001015 | 0.000857 |

### Per-Prefix `R3 vs R4` & `R4 vs R1` Breakdown (`LODO ALL_578`, `Cell ChgMSE` Rel Imp %)

| Protocol | `S` | `R1` CellChgMSE | `R4` (`Init+Init`) | `R3` (`Init+Lat`) | `R4 vs R1` | `R3 vs R4` (95% CI) | `R3 vs R4` PtMAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Column | `10` | 0.002329 | 0.002104 | 0.002041 | `+9.66%` (`[+4.55%, +14.49%]`, p+=100.0%) | `+2.98%` (`[+1.22%, +4.72%]`, p+=99.9%) | `+3.01%` (`[+1.36%, +4.65%]`, p+=100.0%) |
| Fixed-Column | `25` | 0.002310 | 0.002153 | 0.002084 | `+6.80%` (`[+2.09%, +11.29%]`, p+=99.7%) | `+3.20%` (`[+1.56%, +4.86%]`, p+=100.0%) | `+3.19%` (`[+1.57%, +4.92%]`, p+=100.0%) |
| Fixed-Column | `50` | 0.002279 | 0.002135 | 0.002056 | `+6.33%` (`[+1.93%, +10.23%]`, p+=99.8%) | `+3.69%` (`[+1.86%, +5.60%]`, p+=100.0%) | `+3.07%` (`[+1.66%, +4.55%]`, p+=100.0%) |
| Fixed-Column | `100` | 0.002397 | 0.002285 | 0.002218 | `+4.67%` (`[+1.14%, +7.84%]`, p+=99.5%) | `+2.90%` (`[+1.29%, +4.50%]`, p+=100.0%) | `+2.33%` (`[+0.91%, +3.65%]`, p+=99.9%) |
| Equal-Energy | `10` | 0.002174 | 0.002104 | 0.002041 | `+3.23%` (`[+0.43%, +5.78%]`, p+=98.5%) | `+2.98%` (`[+1.22%, +4.72%]`, p+=99.9%) | `+3.01%` (`[+1.36%, +4.65%]`, p+=100.0%) |
| Equal-Energy | `25` | 0.002188 | 0.002153 | 0.002084 | `+1.58%` (`[-2.04%, +4.64%]`, p+=82.5%) | `+3.20%` (`[+1.56%, +4.86%]`, p+=100.0%) | `+3.19%` (`[+1.57%, +4.92%]`, p+=100.0%) |
| Equal-Energy | `50` | 0.002174 | 0.002135 | 0.002056 | `+1.78%` (`[-0.66%, +4.18%]`, p+=92.0%) | `+3.69%` (`[+1.86%, +5.60%]`, p+=100.0%) | `+3.07%` (`[+1.66%, +4.55%]`, p+=100.0%) |
| Equal-Energy | `100` | 0.002283 | 0.002285 | 0.002218 | `-0.06%` (`[-2.72%, +2.67%]`, p+=48.6%) | `+2.90%` (`[+1.29%, +4.50%]`, p+=100.0%) | `+2.33%` (`[+0.91%, +3.65%]`, p+=99.9%) |

### Per-Dataset `R3 vs R4` & `R1 vs R0` (`ALL_S`, `Equal-Energy`)

| Dataset (`N`) | `R0` ChgMSE | `R1` ChgMSE | `R2` ChgMSE | `R4` (`Init+Init`) | `R3` (`Init+Lat`) | `R1 vs R0` | `R3 vs R4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| CALCE (`5`) | 0.000701 | 0.003096 | 0.002508 | 0.002913 | 0.002769 | `-341.62%` (`[-497.45%, -50.80%]`, p+=0.0%) | `+4.96%` (`[+3.89%, +11.79%]`, p+=100.0%) |
| HUST (`44`) | 0.004934 | 0.005097 | 0.003807 | 0.004284 | 0.003907 | `-3.29%` (`[-21.59%, +12.79%]`, p+=35.7%) | `+8.80%` (`[+5.18%, +12.36%]`, p+=100.0%) |
| ISU_ILCC (`142`) | 0.005108 | 0.004010 | 0.004250 | 0.004054 | 0.003901 | `+21.48%` (`[+9.97%, +30.43%]`, p+=100.0%) | `+3.79%` (`[+1.90%, +5.45%]`, p+=100.0%) |
| MATR (`103`) | 0.001910 | 0.001285 | 0.001443 | 0.001313 | 0.001381 | `+32.72%` (`[+19.82%, +43.30%]`, p+=100.0%) | `-5.22%` (`[-9.77%, -0.36%]`, p+=1.8%) |
| MICH (`30`) | 0.001048 | 0.001019 | 0.000950 | 0.000979 | 0.000938 | `+2.76%` (`[-4.41%, +7.14%]`, p+=73.9%) | `+4.19%` (`[-0.27%, +7.45%]`, p+=96.3%) |
| RWTH (`48`) | 0.005173 | 0.000728 | 0.000697 | 0.000681 | 0.000671 | `+85.92%` (`N_clust=1, NaN CI`) | `+1.43%` (`N_clust=1, NaN CI`) |
| SNL (`34`) | 0.002848 | 0.001452 | 0.001675 | 0.001264 | 0.001254 | `+49.03%` (`[+30.07%, +59.63%]`, p+=100.0%) | `+0.74%` (`[-8.61%, +8.74%]`, p+=57.5%) |
| Stanford_2 (`101`) | 0.008852 | 0.001681 | 0.001588 | 0.001706 | 0.001717 | `+81.01%` (`[+77.72%, +83.46%]`, p+=100.0%) | `-0.65%` (`[-4.96%, +3.47%]`, p+=36.9%) |
| Tongji (`69`) | 0.000920 | 0.000695 | 0.000431 | 0.000904 | 0.000800 | `+24.44%` (`[-23.05%, +50.50%]`, p+=77.0%) | `+11.51%` (`[+5.39%, +13.27%]`, p+=100.0%) |
| UL_PUR (`2`) | 0.000116 | 0.000233 | 0.000238 | 0.000242 | 0.000287 | `-99.76%` (`N_clust=1, NaN CI`) | `-18.32%` (`N_clust=1, NaN CI`) |

---

## 3. Empirical Energy Verification (`R3` vs `R4` Parity)

| Scope | Protocol | Arm (`d_act`) | `slotA_24d` | `slotB_24d` | `curve_act` (Theo) | `curve_inact` | `total_78d` |
|---|---|---|---:|---:|---:|---:|---:|
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | `R0` (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 3.000 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | `R1` (`24`) | 0.500 | 0.000 | 0.500 (0.50) | 0.0 | 3.500 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | `R2` (`24`) | 0.000 | 0.500 | 0.500 (0.50) | 0.0 | 3.500 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | `R3` (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 4.000 |
| Full_Train_578 (ALL_TRAIN) | Fixed-Column | `R4` (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 4.000 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | `R0` (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 3.000 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | `R1` (`24`) | 1.000 | 0.000 | 1.000 (1.00) | 0.0 | 4.000 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | `R2` (`24`) | 0.000 | 1.000 | 1.000 (1.00) | 0.0 | 4.000 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | `R3` (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 4.000 |
| Full_Train_578 (ALL_TRAIN) | Equal-Energy | `R4` (`48`) | 0.500 | 0.500 | 1.000 (1.00) | 0.0 | 4.000 |
| LODO_TargetFold (CALCE) | Fixed-Column | `R1` (`24`) | 0.162 | 0.000 | 0.162 (0.50) | 0.0 | 1.205 |
| LODO_TargetFold (CALCE) | Fixed-Column | `R3` (`48`) | 0.162 | 0.165 | 0.327 (1.00) | 0.0 | 1.370 |
| LODO_TargetFold (CALCE) | Fixed-Column | `R4` (`48`) | 0.162 | 0.162 | 0.325 (1.00) | 0.0 | 1.368 |
| LODO_TargetFold (CALCE) | Equal-Energy | `R1` (`24`) | 0.325 | 0.000 | 0.325 (1.00) | 0.0 | 1.368 |
| LODO_TargetFold (CALCE) | Equal-Energy | `R3` (`48`) | 0.162 | 0.165 | 0.327 (1.00) | 0.0 | 1.370 |
| LODO_TargetFold (CALCE) | Equal-Energy | `R4` (`48`) | 0.162 | 0.162 | 0.325 (1.00) | 0.0 | 1.368 |
| LODO_TargetFold (Tongji) | Fixed-Column | `R1` (`24`) | 0.424 | 0.000 | 0.424 (0.50) | 0.0 | 27.354 |
| LODO_TargetFold (Tongji) | Fixed-Column | `R3` (`48`) | 0.424 | 0.405 | 0.829 (1.00) | 0.0 | 27.759 |
| LODO_TargetFold (Tongji) | Fixed-Column | `R4` (`48`) | 0.424 | 0.424 | 0.848 (1.00) | 0.0 | 27.778 |
| LODO_TargetFold (Tongji) | Equal-Energy | `R1` (`24`) | 0.848 | 0.000 | 0.848 (1.00) | 0.0 | 27.778 |
| LODO_TargetFold (Tongji) | Equal-Energy | `R3` (`48`) | 0.424 | 0.405 | 0.829 (1.00) | 0.0 | 27.759 |
| LODO_TargetFold (Tongji) | Equal-Energy | `R4` (`48`) | 0.424 | 0.424 | 0.848 (1.00) | 0.0 | 27.778 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | `R0` (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 6.105 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | `R1` (`24`) | 0.810 | 0.000 | 0.810 (0.50) | 0.0 | 6.915 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | `R2` (`24`) | 0.000 | 0.732 | 0.732 (0.50) | 0.0 | 6.837 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | `R3` (`48`) | 0.810 | 0.732 | 1.542 (1.00) | 0.0 | 7.647 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Fixed-Column | `R4` (`48`) | 0.810 | 0.810 | 1.619 (1.00) | 0.0 | 7.724 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | `R0` (`0`) | 0.000 | 0.000 | 0.000 (0.00) | 0.0 | 6.105 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | `R1` (`24`) | 1.619 | 0.000 | 1.619 (1.00) | 0.0 | 7.724 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | `R2` (`24`) | 0.000 | 1.465 | 1.465 (1.00) | 0.0 | 7.569 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | `R3` (`48`) | 0.810 | 0.732 | 1.542 (1.00) | 0.0 | 7.647 |
| LODO_TargetFold_10Avg (MEAN_10_FOLDS) | Equal-Energy | `R4` (`48`) | 0.810 | 0.810 | 1.619 (1.00) | 0.0 | 7.724 |

---

## 4. Fixed-Horizon (`h = 100, 500, 1000`) Between/Within-Domain Decomposition & Survivor Selection Bias

### 4.1 Long-Life Survivor Selection Bias (`S=10` & `S=100`)

| `S` | Horizon | Valid Cells (`% of 578`) | Clusters | Datasets | Surviving Composition |
|---:|---|---:|---:|---:|---|
| `10` | `h=100` | 578 (100.0%) | 271 | 10 | CALCE:5/5, HUST:44/44, ISU_ILCC:142/142, MATR:103/103, MICH:30/30, RWTH:48/48, SNL:34/34, Stanford_2:101/101, Tongji:69/69, UL_PUR:2/2 |
| `10` | `h=500` | 397 (68.7%) | 220 | 7 | CALCE:3/5, HUST:44/44, ISU_ILCC:109/142, MATR:80/103, RWTH:48/48, SNL:17/34, Stanford_2:96/101 |
| `10` | `h=1000` | 117 (20.2%) | 104 | 5 | HUST:44/44, ISU_ILCC:46/142, MATR:14/103, SNL:7/34, Stanford_2:6/101 |
| `10` | `ALL_FUTURE` | 578 (100.0%) | 271 | 10 | CALCE:5/5, HUST:44/44, ISU_ILCC:142/142, MATR:103/103, MICH:30/30, RWTH:48/48, SNL:34/34, Stanford_2:101/101, Tongji:69/69, UL_PUR:2/2 |
| `100` | `h=100` | 566 (97.9%) | 270 | 10 | CALCE:5/5, HUST:44/44, ISU_ILCC:141/142, MATR:103/103, MICH:29/30, RWTH:48/48, SNL:33/34, Stanford_2:101/101, Tongji:61/69, UL_PUR:1/2 |
| `100` | `h=500` | 337 (58.3%) | 197 | 7 | CALCE:2/5, HUST:44/44, ISU_ILCC:88/142, MATR:70/103, RWTH:40/48, SNL:14/34, Stanford_2:79/101 |
| `100` | `h=1000` | 101 (17.5%) | 91 | 5 | HUST:44/44, ISU_ILCC:40/142, MATR:9/103, SNL:7/34, Stanford_2:1/101 |
| `100` | `ALL_FUTURE` | 578 (100.0%) | 271 | 10 | CALCE:5/5, HUST:44/44, ISU_ILCC:142/142, MATR:103/103, MICH:30/30, RWTH:48/48, SNL:34/34, Stanford_2:101/101, Tongji:69/69, UL_PUR:2/2 |

### 4.2 Fixed-Horizon Between-Domain Bias vs Within-Domain Ranking (`Equal-Energy`, `S=100` & `S=10`)

| `S` | Horizon (`N`) | Arm | Total ChgMSE | Between Bias MSE (`%`) | Macro `|Bias|` | Within Demeaned MSE | Within Spearman $\rho$ Macro (Cell-Wt) |
|---:|---|---|---:|---:|---:|---:|---:|
| `10` | `h=100` (`578`) | `R0` | 0.000821 | 0.000450 (54.8%) | 0.01904 | 0.000371 | 0.1738 (0.2627) |
| `10` | `h=100` (`578`) | `R1` | 0.000806 | 0.000595 (73.8%) | 0.02076 | 0.000212 | 0.3173 (0.3882) |
| `10` | `h=100` (`578`) | `R2` | 0.000568 | 0.000345 (60.6%) | 0.01683 | 0.000224 | 0.2627 (0.3337) |
| `10` | `h=100` (`578`) | `R3` | 0.000681 | 0.000462 (67.8%) | 0.01864 | 0.000219 | 0.3375 (0.3781) |
| `10` | `h=100` (`578`) | `R4` | 0.000811 | 0.000590 (72.8%) | 0.02043 | 0.000220 | 0.3698 (0.4119) |
| `10` | `h=500` (`397`) | `R0` | 0.011703 | 0.008559 (73.1%) | 0.07521 | 0.003145 | -0.0391 (-0.0830) |
| `10` | `h=500` (`397`) | `R1` | 0.003147 | 0.000955 (30.3%) | 0.03687 | 0.002193 | 0.2378 (0.1593) |
| `10` | `h=500` (`397`) | `R2` | 0.003887 | 0.001479 (38.0%) | 0.04379 | 0.002409 | 0.0788 (-0.0844) |
| `10` | `h=500` (`397`) | `R3` | 0.002906 | 0.000855 (29.4%) | 0.03376 | 0.002051 | 0.2441 (0.1465) |
| `10` | `h=500` (`397`) | `R4` | 0.002946 | 0.000879 (29.8%) | 0.03401 | 0.002067 | 0.3281 (0.2376) |
| `10` | `h=1000` (`117`) | `R0` | 0.012731 | 0.009186 (72.2%) | 0.08202 | 0.003546 | 0.0728 (-0.0430) |
| `10` | `h=1000` (`117`) | `R1` | 0.009281 | 0.006697 (72.2%) | 0.04451 | 0.002584 | 0.1994 (0.3072) |
| `10` | `h=1000` (`117`) | `R2` | 0.009997 | 0.007097 (71.0%) | 0.04045 | 0.002900 | 0.0999 (0.1088) |
| `10` | `h=1000` (`117`) | `R3` | 0.007866 | 0.005332 (67.8%) | 0.04587 | 0.002533 | 0.2060 (0.2302) |
| `10` | `h=1000` (`117`) | `R4` | 0.008281 | 0.005886 (71.1%) | 0.03989 | 0.002395 | 0.2277 (0.3127) |
| `10` | `ALL_FUTURE` (`578`) | `R0` | 0.003436 | 0.002246 (65.4%) | 0.03297 | 0.001190 | 0.2781 (0.2114) |
| `10` | `ALL_FUTURE` (`578`) | `R1` | 0.000813 | 0.000201 (24.7%) | 0.01752 | 0.000612 | 0.3919 (0.3528) |
| `10` | `ALL_FUTURE` (`578`) | `R2` | 0.000803 | 0.000180 (22.4%) | 0.01569 | 0.000624 | 0.3623 (0.3457) |
| `10` | `ALL_FUTURE` (`578`) | `R3` | 0.000714 | 0.000143 (20.1%) | 0.01530 | 0.000570 | 0.3811 (0.3729) |
| `10` | `ALL_FUTURE` (`578`) | `R4` | 0.000773 | 0.000170 (22.0%) | 0.01653 | 0.000603 | 0.3886 (0.3501) |
| `100` | `h=100` (`566`) | `R0` | 0.000434 | 0.000123 (28.3%) | 0.01098 | 0.000311 | 0.4389 (0.2724) |
| `100` | `h=100` (`566`) | `R1` | 0.000556 | 0.000307 (55.1%) | 0.01489 | 0.000250 | 0.1602 (0.1229) |
| `100` | `h=100` (`566`) | `R2` | 0.000375 | 0.000120 (32.1%) | 0.00933 | 0.000255 | 0.2130 (0.2156) |
| `100` | `h=100` (`566`) | `R3` | 0.000460 | 0.000214 (46.4%) | 0.01236 | 0.000247 | 0.2086 (0.2056) |
| `100` | `h=100` (`566`) | `R4` | 0.000558 | 0.000297 (53.3%) | 0.01417 | 0.000260 | 0.1572 (0.1107) |
| `100` | `h=500` (`337`) | `R0` | 0.009148 | 0.006867 (75.1%) | 0.07187 | 0.002281 | 0.0101 (0.0430) |
| `100` | `h=500` (`337`) | `R1` | 0.003834 | 0.001833 (47.8%) | 0.04253 | 0.002001 | 0.1673 (0.1268) |
| `100` | `h=500` (`337`) | `R2` | 0.004698 | 0.002517 (53.6%) | 0.04845 | 0.002181 | -0.0418 (-0.1223) |
| `100` | `h=500` (`337`) | `R3` | 0.003880 | 0.001923 (49.6%) | 0.04435 | 0.001957 | 0.1498 (0.0475) |
| `100` | `h=500` (`337`) | `R4` | 0.003793 | 0.001817 (47.9%) | 0.04155 | 0.001976 | 0.2702 (0.1961) |
| `100` | `h=1000` (`101`) | `R0` | 0.012665 | 0.010226 (80.7%) | 0.08504 | 0.002439 | 0.2255 (-0.0216) |
| `100` | `h=1000` (`101`) | `R1` | 0.014863 | 0.012427 (83.6%) | 0.06319 | 0.002436 | 0.3881 (0.3141) |
| `100` | `h=1000` (`101`) | `R2` | 0.015238 | 0.012811 (84.1%) | 0.05969 | 0.002426 | 0.2504 (0.1918) |
| `100` | `h=1000` (`101`) | `R3` | 0.014876 | 0.012216 (82.1%) | 0.05924 | 0.002660 | 0.3260 (0.2238) |
| `100` | `h=1000` (`101`) | `R4` | 0.015589 | 0.013059 (83.8%) | 0.05732 | 0.002530 | 0.3386 (0.2697) |
| `100` | `ALL_FUTURE` (`578`) | `R0` | 0.002373 | 0.001235 (52.1%) | 0.02393 | 0.001137 | 0.5814 (0.5445) |
| `100` | `ALL_FUTURE` (`578`) | `R1` | 0.000900 | 0.000118 (13.1%) | 0.01181 | 0.000781 | 0.4324 (0.4262) |
| `100` | `ALL_FUTURE` (`578`) | `R2` | 0.000844 | 0.000065 (7.7%) | 0.00966 | 0.000779 | 0.5281 (0.5010) |
| `100` | `ALL_FUTURE` (`578`) | `R3` | 0.000836 | 0.000060 (7.2%) | 0.00968 | 0.000776 | 0.4995 (0.4787) |
| `100` | `ALL_FUTURE` (`578`) | `R4` | 0.000883 | 0.000063 (7.2%) | 0.00911 | 0.000820 | 0.4507 (0.4319) |

---

## 5. Strictly Leak-Free Cross-Source Prior Divergence Diagnostic (`LOSO-9 R1`, 0 New Architectures)

> Every sub-model evaluated on target domain $T$ was trained on 8 other domains excluding BOTH $T$ and one source domain $s_m$ (45 leave-2-out pairs, 100% blind to $T$ and zero target future labels accessed for divergence computation).

### 5.1 Pre-Test Cross-Source Divergence & Early-Warning Rank across All 10 Domains

| Target Dataset (`N`) | `CrossSrc Std (All)` | `CrossSrc Std (S100,h500)` | `|R1-R0| Shift` | `Min Centroid L2` | `Mahalanobis` | `LogReg Entropy` | `R0` ChgMSE | `R1` ChgMSE | `R1 vs R0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RWTH (`N=48`) | 0.06703 | 0.05314 | 0.08027 | 8.03 | 8.50 | 0.655 | 0.005173 | 0.000728 | `+85.92%` |
| HUST (`N=44`) | 0.04905 | 0.05075 | 0.05999 | 3.01 | 5.16 | 0.247 | 0.004934 | 0.005097 | `-3.29%` |
| ISU_ILCC (`N=142`) | 0.03459 | 0.03250 | 0.03171 | 3.29 | 5.46 | 0.350 | 0.005108 | 0.004010 | `+21.49%` |
| Stanford_2 (`N=101`) | 0.03059 | 0.01760 | 0.11506 | 3.16 | 5.62 | 0.014 | 0.008852 | 0.001681 | `+81.01%` |
| MATR (`N=103`) | 0.02977 | 0.01240 | 0.03022 | 2.43 | 5.14 | 0.464 | 0.001910 | 0.001285 | `+32.72%` |
| SNL (`N=34`) | 0.02286 | 0.02015 | 0.03055 | 2.13 | 4.86 | 0.737 | 0.002848 | 0.001452 | `+49.03%` |
| Tongji (`N=69`) | 0.02028 | 0.02355 | 0.03409 | 2.29 | 4.62 | 0.474 | 0.000920 | 0.000695 | `+24.44%` |
| CALCE (`N=5`) | 0.01937 | 0.01607 | 0.06847 | 2.11 | 2.41 | 0.485 | 0.000701 | 0.003096 | `-341.62%` |
| UL_PUR (`N=2`) | 0.01924 | 0.01276 | 0.02551 | 2.01 | 3.98 | 0.862 | 0.000116 | 0.000233 | `-99.76%` |
| MICH (`N=30`) | 0.01800 | 0.01731 | 0.02075 | 2.19 | 2.14 | 0.869 | 0.001048 | 0.001019 | `+2.76%` |

### 5.2 Pre-Test Early-Warning Correlations & AUROC against Actual Negative Transfer (`R1 - R0 > 0`)

| Pre-Test Signal | Cell (`N=578`) Spearman $\rho$ | Cell AUROC (`R1 > R0`) | Cell AUROC (`R1 > 1.5*R0`) | Domain (`N=10`) Spearman $\rho$ | Domain AUROC (`neg`) |
|---|---:|---:|---:|---:|---:|
| `cross_source_std_all` | -0.1866 | 0.5303 | 0.5515 | -0.5394 | 0.3810 |
| `cross_source_std_s100_h500` | +0.1154 | 0.6748 | 0.6539 | -0.3576 | 0.3810 |
| `cross_source_range_s100_h500` | +0.1023 | 0.6558 | 0.6550 | -0.3576 | 0.3810 |
| `r1_minus_r0_shift` | -0.6400 | 0.2606 | 0.2882 | -0.3455 | 0.5238 |
| `min_centroid_l2` | -0.3748 | 0.4471 | 0.4972 | -0.6242 | 0.1905 |
| `mahalanobis_dist` | -0.2434 | 0.4469 | 0.5294 | -0.6970 | 0.2857 |
| `source_logreg_entropy` | +0.3220 | 0.5726 | 0.5112 | +0.2000 | 0.5238 |

### 5.3 Top-5 `CALCE` & `Tongji` Cells by Leak-Free Cross-Source `R1` Divergence

| Dataset | Cell | `CrossSrc Std (All)` | `CrossSrc Std (h500)` | `|R1-R0| Shift` | `Min Centroid L2` | `R0` ChgMSE | `R1` ChgMSE | `R1 vs R0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CALCE | `#1:CALCE_CX2_35.pkl` | 0.02061 | 0.01773 | 0.06249 | 2.11 | 0.00078 | 0.00424 | `-443.3%` |
| CALCE | `#2:CALCE_CS2_34.pkl` | 0.01939 | 0.01732 | 0.07358 | 2.06 | 0.00060 | 0.00081 | `-34.3%` |
| CALCE | `#3:CALCE_CS2_33.pkl` | 0.01912 | 0.01809 | 0.07169 | 2.16 | 0.00062 | 0.00103 | `-66.9%` |
| CALCE | `#4:CALCE_CX2_33.pkl` | 0.01906 | 0.01441 | 0.06679 | 2.00 | 0.00016 | 0.00205 | `-1188.9%` |
| CALCE | `#5:CALCE_CX2_16.pkl` | 0.01866 | 0.01280 | 0.06780 | 2.20 | 0.00134 | 0.00734 | `-446.8%` |
| Tongji | `#1:Tongji1_CY35-05_1--1.pkl` | 0.02429 | 0.03122 | 0.05307 | 2.63 | 0.00055 | 0.00028 | `+48.5%` |
| Tongji | `#2:Tongji1_CY45-05_1--1.pkl` | 0.02404 | 0.03039 | 0.05040 | 2.63 | 0.00110 | 0.00018 | `+83.8%` |
| Tongji | `#3:Tongji1_CY45-05_1--9.pkl` | 0.02398 | 0.03088 | 0.05000 | 2.62 | 0.00093 | 0.00015 | `+84.3%` |
| Tongji | `#4:Tongji1_CY45-05_1--7.pkl` | 0.02385 | 0.03028 | 0.04890 | 2.63 | 0.00085 | 0.00013 | `+85.0%` |
| Tongji | `#5:Tongji1_CY45-05_1--2.pkl` | 0.02312 | 0.02873 | 0.04829 | 2.63 | 0.00144 | 0.00033 | `+77.2%` |

---

## 6. Closure Synthesis (3 Core Questions, Branch 2 Decision & Cross-Source Divergence Reality Check)

1. **Does Initial State (`R1`) Mainly Improve Between-Domain Calibration?** **YES.** At `S=100, ALL_FUTURE`, `R1` cuts `Between Bias MSE` by `90.4%` (`0.001235 -> 0.000118`, share dropping `52.1% -> 13.1%`), and at `S=10, h=500` cuts `Between Bias MSE` by `88.8%` (`0.008559 -> 0.000955`) while rescuing Spearman $\rho$ from `-0.0391` (`R0`) to `+0.2378`.
2. **Does Current State (`R3`) Beat Duplicate Control (`R4`)?** **YES, statistically robustly across global & sensitivity benchmarks**, even though `R4` captures pure optimization/capacity-doubling shift under `Fixed-Column` (`+6.87%` over `R1`) vs `+1.61%` (`Equal-Energy`, NS). Beyond `R4`, `R3` still improves `LODO ALL_578` Cell ChgMSE by **`+3.19%`** (`[+1.72%, +4.64%]`, `p+=100.0%`), PtMAPE by **`+2.90%`** (`[+1.58%, +4.20%]`), `MACRO_10_DS` Cell ChgMSE by `+3.90%`, `EXCL_STANFORD2_RWTH` by **`+3.88%`** (`[+2.23%, +5.40%]`), and wins at every prefix `S=10` (`+2.98%`), `25` (`+3.20%`), `50` (`+3.69%`), `100` (`+2.90%`), driven by `Tongji (+11.51%)`, `HUST (+8.80%)`, `CALCE (+4.96%)`, `MICH (+4.19%)`, and `ISU_ILCC (+3.79%)` (`MATR` regresses `-5.22%`).
3. **Does Current State (`R3`) Improve Within-Domain Individual Ranking over `R4`?** **Only at short/cumulative horizons (`S=100, h=100` Spearman $\rho$: `0.2086 vs 0.1572`; `S=100, ALL_FUTURE`: `0.4995 vs 0.4507`), NOT at long horizons `h=500/1000`**, where `R4` matches or exceeds `R3` (`S=100, h=500`: `R4 0.2702 vs R3 0.1498`; `S=100, h=1000` with `101/578 = 17.5%` survivor bias: `R1 0.3881`, `R4 0.3386`, `R3 0.3260`).
4. **Final Branch 2 (Mamba Evolution Stream) Architectural Decision**: **YES (Conditional / Low-Dimensional Summary)**: adding causal per-cycle `Voltage/ICA` summary into Branch 2 provides a statistically robust, duplicate-controlled `+3.2%–3.9%` LODO trajectory error reduction (especially in evolving-state protocols and `S=10..100` short/mid horizons), while **NOT** replacing initial-state regime conditioning or expecting it to solve `h=500/1000` knee-ranking alone.
5. **Cross-Source Prior Divergence Warning Check (`CALCE` & `Tongji`)**: **Negative / Nuanced Result.** Pre-test cross-source `R1` disagreement (`cross_source_std_all`) and prior distance (`min_centroid_l2`, `mahalanobis_dist`) correlate **negatively** with domain-level `R1 - R0` failure (`domain rho = -0.539 / -0.624 / -0.697`; `domain AUROC = 0.19–0.38`). Reason: `RWTH` (`+85.92%` huge gain!) sits farthest OOD (`std=0.06703, L2=8.03`), whereas `CALCE` (`-341.62%` worst failure!) sits quietly inside `ISU_ILCC`'s voltage-space hull (`std=0.01937, L2=2.11, Mahal=2.41`), causing all 9 source combinations to agree confidently on the wrong chemistry mapping. Only `cross_source_std_s100_h500` (cell `AUROC = 0.6748`) and `source_logreg_entropy` (cell `rho = +0.3220`) show partial cell-level warning value.


