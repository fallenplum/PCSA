# Phase 5-0 (Stage 1: CPU Verification of C0 / C1 / C2) Report

> [!IMPORTANT]
> - **Stage 1 Scope & Sealed Test**: CPU-only (`566.7s` total; 98-step seq extraction `286.7s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, `S in {10, 25, 50, 100}`. Zero `C3/C4` Mamba2 training performed in this stage.
> - **Mandatory Relative-SOC ICA Disclaimer**: All 24d state sequence features `v_t` (`t=3..100`) are computed on a **relative SOC (0..1) uniform-voltage-bin proxy**, NOT absolute capacity `Ah`, and are NOT strict physical ICA.
> - **Sensitivity Disclaimer**: `EXCL_STANFORD2_RWTH` (8 datasets / `429` cells) is strictly a sensitivity check and never replaces primary 10-dataset LODO.

## 1. Stage 1 Gate Verdict

**Stage 1 Gate Decision**: **`PASS (STAGE 1 GATE CLEARED -> AWAITING HUMAN APPROVAL FOR STAGE 2 C3/C4)`**

- **`C2 vs C0 (R2 Latest)` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE `+16.11%` (`[+10.28%, +21.65%]`, p+=100.0%); PtMAPE `+12.99%` (`[+9.46%, +16.26%]`, p+=100.0%); `EXCL_STANFORD2_RWTH` `+22.94%` (`[+17.25%, +27.97%]`, p+=100.0%).
- **`C2 vs C1 (R3 Init+Latest)` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE `+14.20%` (`[+8.86%, +19.27%]`, p+=100.0%); PtMAPE `+11.81%` (`[+8.46%, +14.78%]`, p+=100.0%); `EXCL_STANFORD2_RWTH` `+19.93%` (`[+15.26%, +24.23%]`, p+=100.0%).
- **`MACRO_10_DS` Cell ChgMSE**: `C0=0.001759`, `C1=0.001762`, `C2=0.001522` (`wins_both=True`).
- **Dual-Seed Consistency (`C2 < min(C0, C1)` on `ALL_578 CellChgMSE`)**: `seed42=True`, `seed2024=True`.

---

## 2. Primary 10-Fold LODO & `VAL_183` Performance (`ALL_S`, 2-Seed Mean)

| Arm | Description | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10_DS` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |
|---|---|---:|---:|---:|---:|
| `C0` | R2 Latest (S-2..S) | 4.587% / 3.545% / 0.003747 / 0.002148 | 3.512% / 0.001759 | 4.940% / 0.002443 | 2.316% / 0.000840 |
| `C1` | R3 Initial+Latest (1..3 & S-2..S) | 4.526% / 3.606% / 0.003517 / 0.002101 | 3.590% / 0.001762 | 4.845% / 0.002351 | 2.363% / 0.000854 |
| `C2` | C1 + Full Seq Mean-Pool (v_3..v_S) | 3.991% / 3.444% / 0.002525 / 0.001802 | 3.344% / 0.001522 | 4.097% / 0.001882 | 2.327% / 0.000873 |

### Per-Prefix Breakdown & Paired Comparisons (`LODO ALL_578`)

| `S` | `C0` (`R2`) CellChgMSE | `C1` (`R3`) CellChgMSE | `C2` (`Pool`) CellChgMSE | `C2 vs C0` CellChgMSE | `C2 vs C1` CellChgMSE | `C2 vs C1` PtMAPE |
|---:|---:|---:|---:|---:|---:|---:|
| `10` | 0.002155 | 0.002041 | 0.001889 | `+12.35%` (`[+5.14%, +19.21%]`, p+=100.0%) | `+7.45%` (`[+1.11%, +13.58%]`, p+=99.0%) | `+9.84%` (`[+5.76%, +13.46%]`, p+=100.0%) |
| `25` | 0.002125 | 0.002084 | 0.001844 | `+13.18%` (`[+5.81%, +19.85%]`, p+=100.0%) | `+11.51%` (`[+6.00%, +16.73%]`, p+=100.0%) | `+10.49%` (`[+6.86%, +13.68%]`, p+=100.0%) |
| `50` | 0.002102 | 0.002056 | 0.001749 | `+16.76%` (`[+10.88%, +22.17%]`, p+=100.0%) | `+14.93%` (`[+9.44%, +20.02%]`, p+=100.0%) | `+11.92%` (`[+8.64%, +14.84%]`, p+=100.0%) |
| `100` | 0.002214 | 0.002218 | 0.001723 | `+22.14%` (`[+17.36%, +26.69%]`, p+=100.0%) | `+22.31%` (`[+16.97%, +27.46%]`, p+=100.0%) | `+15.09%` (`[+12.05%, +17.95%]`, p+=100.0%) |

### Per-Dataset Paired Improvement (`ALL_S`, `LODO_578`)

| Dataset (`N`) | `C0` (`R2`) | `C1` (`R3`) | `C2` (`Pool`) | `C2 vs C0` (95% CI) | `C2 vs C1` (95% CI) |
|---|---:|---:|---:|---:|---:|
| CALCE (`5`) | 0.002508 | 0.002769 | 0.002480 | `+1.13%` (`[-0.06%, +11.00%]`, p+=75.0%) | `+10.44%` (`[+7.49%, +30.99%]`, p+=100.0%) |
| HUST (`44`) | 0.003807 | 0.003907 | 0.002629 | `+30.96%` (`[+27.44%, +34.49%]`, p+=100.0%) | `+32.73%` (`[+26.60%, +38.68%]`, p+=100.0%) |
| ISU_ILCC (`142`) | 0.004250 | 0.003901 | 0.003017 | `+29.02%` (`[+22.39%, +34.83%]`, p+=100.0%) | `+22.66%` (`[+15.43%, +28.70%]`, p+=100.0%) |
| MATR (`103`) | 0.001443 | 0.001381 | 0.001358 | `+5.93%` (`[+3.19%, +8.24%]`, p+=100.0%) | `+1.71%` (`[-9.51%, +10.53%]`, p+=58.7%) |
| MICH (`30`) | 0.000950 | 0.000938 | 0.000888 | `+6.55%` (`[+5.25%, +8.10%]`, p+=100.0%) | `+5.33%` (`[+4.05%, +5.93%]`, p+=100.0%) |
| RWTH (`48`) | 0.000697 | 0.000671 | 0.000970 | `-39.26%` (`N_clust=1, NaN CI`) | `-44.58%` (`N_clust=1, NaN CI`) |
| SNL (`34`) | 0.001675 | 0.001254 | 0.001030 | `+38.49%` (`[+25.18%, +48.63%]`, p+=100.0%) | `+17.86%` (`[-1.04%, +35.49%]`, p+=95.9%) |
| Stanford_2 (`101`) | 0.001588 | 0.001717 | 0.001858 | `-16.96%` (`[-18.42%, -15.46%]`, p+=0.0%) | `-8.18%` (`[-16.19%, -0.79%]`, p+=1.5%) |
| Tongji (`69`) | 0.000431 | 0.000800 | 0.000710 | `-64.63%` (`[-89.69%, -9.70%]`, p+=0.7%) | `+11.20%` (`[-6.74%, +30.50%]`, p+=75.8%) |
| UL_PUR (`2`) | 0.000238 | 0.000287 | 0.000280 | `-17.52%` (`N_clust=1, NaN CI`) | `+2.30%` (`N_clust=1, NaN CI`) |

---

## 3. Fixed-Horizon (`h=100, 500, 1000`) & Dual-Seed Consistency

| `S` | Horizon (`N`) | Arm | Total ChgMSE | Between Bias MSE (`%`) | Within Demeaned MSE | Within Spearman $\rho$ Macro (Cell-Wt) |
|---:|---|---|---:|---:|---:|---:|
| `10` | `h=100` (`578`) | `C0` | 0.000568 | 0.000345 (60.6%) | 0.000224 | 0.2627 (0.3337) |
| `10` | `h=100` (`578`) | `C1` | 0.000681 | 0.000462 (67.8%) | 0.000219 | 0.3375 (0.3781) |
| `10` | `h=100` (`578`) | `C2` | 0.000754 | 0.000506 (67.1%) | 0.000248 | 0.2636 (0.2841) |
| `10` | `h=500` (`397`) | `C0` | 0.003887 | 0.001479 (38.0%) | 0.002409 | 0.0788 (-0.0844) |
| `10` | `h=500` (`397`) | `C1` | 0.002906 | 0.000855 (29.4%) | 0.002051 | 0.2441 (0.1465) |
| `10` | `h=500` (`397`) | `C2` | 0.003231 | 0.001091 (33.8%) | 0.002140 | 0.1687 (0.0580) |
| `10` | `h=1000` (`117`) | `C0` | 0.009997 | 0.007097 (71.0%) | 0.002900 | 0.0999 (0.1088) |
| `10` | `h=1000` (`117`) | `C1` | 0.007866 | 0.005332 (67.8%) | 0.002533 | 0.2060 (0.2302) |
| `10` | `h=1000` (`117`) | `C2` | 0.004429 | 0.001888 (42.6%) | 0.002541 | 0.2086 (0.1951) |
| `10` | `ALL_FUTURE` (`578`) | `C0` | 0.000803 | 0.000180 (22.4%) | 0.000624 | 0.3623 (0.3457) |
| `10` | `ALL_FUTURE` (`578`) | `C1` | 0.000714 | 0.000143 (20.1%) | 0.000570 | 0.3811 (0.3729) |
| `10` | `ALL_FUTURE` (`578`) | `C2` | 0.000741 | 0.000251 (33.9%) | 0.000490 | 0.3735 (0.3500) |
| `100` | `h=100` (`566`) | `C0` | 0.000375 | 0.000120 (32.1%) | 0.000255 | 0.2130 (0.2156) |
| `100` | `h=100` (`566`) | `C1` | 0.000460 | 0.000214 (46.4%) | 0.000247 | 0.2086 (0.2056) |
| `100` | `h=100` (`566`) | `C2` | 0.000454 | 0.000202 (44.4%) | 0.000252 | 0.2068 (0.2183) |
| `100` | `h=500` (`337`) | `C0` | 0.004698 | 0.002517 (53.6%) | 0.002181 | -0.0418 (-0.1223) |
| `100` | `h=500` (`337`) | `C1` | 0.003880 | 0.001923 (49.6%) | 0.001957 | 0.1498 (0.0475) |
| `100` | `h=500` (`337`) | `C2` | 0.003146 | 0.001316 (41.8%) | 0.001830 | 0.1514 (0.0546) |
| `100` | `h=1000` (`101`) | `C0` | 0.015238 | 0.012811 (84.1%) | 0.002426 | 0.2504 (0.1918) |
| `100` | `h=1000` (`101`) | `C1` | 0.014876 | 0.012216 (82.1%) | 0.002660 | 0.3260 (0.2238) |
| `100` | `h=1000` (`101`) | `C2` | 0.007639 | 0.005446 (71.3%) | 0.002193 | 0.3656 (0.2357) |
| `100` | `ALL_FUTURE` (`578`) | `C0` | 0.000844 | 0.000065 (7.7%) | 0.000779 | 0.5281 (0.5010) |
| `100` | `ALL_FUTURE` (`578`) | `C1` | 0.000836 | 0.000060 (7.2%) | 0.000776 | 0.4995 (0.4787) |
| `100` | `ALL_FUTURE` (`578`) | `C2` | 0.000659 | 0.000081 (12.2%) | 0.000579 | 0.5352 (0.4874) |

### Dual-Seed Consistency (`seed42` vs `seed2024`, `ALL_S`)

| Scope | Arm | `seed42` PtMAPE / CellChgMSE | `seed2024` PtMAPE / CellChgMSE | `|Diff|` PtMAPE / CellChgMSE |
|---|---|---:|---:|---:|
| LODO_ALL_578 | `C0` | 4.452% / 0.002060 | 4.723% / 0.002237 | 0.2713pp / 0.000178 |
| LODO_ALL_578 | `C1` | 4.416% / 0.002036 | 4.636% / 0.002165 | 0.2202pp / 0.000129 |
| LODO_ALL_578 | `C2` | 3.867% / 0.001716 | 4.116% / 0.001888 | 0.2485pp / 0.000172 |
| LODO_MACRO | `C0` | 3.400% / 0.001697 | 3.624% / 0.001821 | 0.2239pp / 0.000124 |
| LODO_MACRO | `C1` | 3.460% / 0.001701 | 3.719% / 0.001824 | 0.2586pp / 0.000123 |
| LODO_MACRO | `C2` | 3.167% / 0.001419 | 3.521% / 0.001625 | 0.3547pp / 0.000205 |
| LODO_SENSITIVITY_SUBSET | `C0` | 4.777% / 0.002332 | 5.103% / 0.002554 | 0.3259pp / 0.000222 |
| LODO_SENSITIVITY_SUBSET | `C1` | 4.717% / 0.002267 | 4.973% / 0.002435 | 0.2560pp / 0.000168 |
| LODO_SENSITIVITY_SUBSET | `C2` | 4.033% / 0.001870 | 4.162% / 0.001895 | 0.1291pp / 0.000025 |
| VAL_183 | `C0` | 2.319% / 0.000841 | 2.314% / 0.000839 | 0.0054pp / 0.000002 |
| VAL_183 | `C1` | 2.361% / 0.000857 | 2.366% / 0.000851 | 0.0044pp / 0.000006 |
| VAL_183 | `C2` | 2.288% / 0.000850 | 2.366% / 0.000896 | 0.0775pp / 0.000046 |

---

## 4. Parameter Count, Training Time & Inference Cost (Plus Conditional Stage-2 Budget)

| Arm | Status | Params | 20-Run LODO Train (s) | Per-Run Train (s) | Infer (ms/cell-prefix) | `h_seq` Energy |
|---|---|---:|---:|---:|---:|---:|
| `C0` | EXECUTED_STAGE1 | 7396 | 21.71 | 1.085 | 0.0031 | 0.0 |
| `C1` | EXECUTED_STAGE1 | 7396 | 21.66 | 1.083 | 0.0022 | 0.0 |
| `C2` | EXECUTED_STAGE1 | 11052 | 197.25 | 9.862 | 0.0307 | 0.3844 |
| `C3_DenseMamba2_Spec` | PROPOSED_STAGE2_NOT_RUN | 11024 | -1.0 | -1.0 | -1.0 | -1.0 |

### Conditional Stage 2 (`C3` & `C4`) Compute Budget & Strict Protocol (NOT EXECUTED — AWAITING APPROVAL)
- **Matched Architecture (`d_seq=16`)**: `C2` total params = **`11052`** (`seq_enc=2632`, `head=8420`) vs native `C3` (`DenseMamba2(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8)`, zero modification to internal `Δ/A/B/C`) total params = **`11024`** (`seq_enc=2604`, `head=8420`), full-model gap = **`0.25%`**. Sequence branch feeds causal last-valid token `h_S` (`d_seq=16`, LayerNorm-normalized `/ sqrt(16)`) alongside `C1` (`78d`) into the exact identical `94 -> 64 -> 36` head.
- **`C4` Independent Shuffled Negative Control**: Keeps `v_3` (index `0`) and `v_S` (index `S-3`) strictly fixed, and applies a deterministic per-`(cell, S, seed)` random permutation ONLY to intermediate causal tokens `v_4..v_{S-1}` (`L_S >= 4`). Zero cycle-index embeddings or time-positional encodings that could leak original order; trained and evaluated completely independently across 10 LODO folds × 2 seeds + Val.
- **Measured Resource Budget (per arm: 20 LODO runs + 2 Val runs)**: Sequential single-thread CPU benchmark of `DenseMamba2(16,8)` measures `~0.468s/step` (`~187s/run`, i.e., **~69 min per arm / ~138 min for C3+C4** on 1 CPU thread), whereas CUDA GPU (`torch.cuda.is_available() == True`) executes the dense `98x98` causal SSD kernel in **~2–4 min per arm** (`< 10 min` for full `C3+C4` 10-fold LODO × 2 seeds).

