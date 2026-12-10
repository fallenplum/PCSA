# Phase IntraMamba-Final: Failure Attribution, A4 Lock-In, and Full Official BatteryMFormer-Full-V10 Benchmark

> **Base Commit**: `5fdc3b00c5b852e31c3b563ea70bdc1da146d3f9`  
> **Hardware**: Dedicated NVIDIA RTX A6000 (48 GB, GPU 5, `ubuntu`)  
> **Data Split**: Certified V10 `Train_578 -> VAL_183`, `S = {10, 25, 50, 100}`, `seed = {42, 2024}`  
> **Redlines**: `test_accessed = False` everywhere (`Test_171` strictly sealed); ZERO LODO; ZERO hyperparameter search; ONLY 4 new formal trainings executed (`A4 × 2` + `BatteryMFormer-Full-V10 × 2`); historical `CE0`, `Arm B`, `M0`, `A0–A3` reused without retraining.

---

## Executive Summary

1. **Stage 1 (Zero-Retraining Diagnostics on Frozen `A0–A3`)** resolved all three open mysteries from Phase IntraMamba:
   - **Why `A3` MacroDS reversed (`0.0005856 -> 0.0006390`) despite global Cell MSE improving (`0.0006891 -> 0.0006505`)**: `CALCE` (only 4 VAL cells = `2.2%` global weight, but `1/7 = 14.3%` MacroDS weight) jumped from `A2 = 0.000222` to `A3 = 0.000799` (`+0.000577`, contributing `+0.000082` to MacroDS — more than 100% of the `+0.000053` reversal), driven overwhelmingly by `A3 seed=42` at `S=10` and strongly linked to `CALCE`'s high auxiliary voltage error (`109.1 mV`; domain Spearman `rho = +0.6429`).
   - **Linear physical polarization vs nonlinear residual (`A3`)**: `A3` genuinely relies on the fixed 4-scale linear polarization basis (`E[η_lin²] = 0.0444 V²` vs `E[η_nl²] = 0.0019 V²`, a **23× energy ratio**; linear-only RMSE drops from `184.3 mV` to `58.9 mV`, whereas nonlinear-only RMSE is `211.7 mV`, worse than predicting zero; only `3.8%–5.1%` near `±100 mV` saturation). However, while cross-seed correlation of `R_0..R_4` is high (`r = 0.86–0.95`), individual fast-timescale splitting (`R_0` vs `R_1`) shifts across seeds due to basis collinearity, and unsupervised rest-point relaxation error remains `~143 mV`.
   - **Why flattening `Δt` improved frozen `A2/A3`**: Zero-step handling (`0.56%` of tokens) has negligible impact (`const_keep0 = 0.000647` vs `const_allvalid = 0.000646` on `A2`). Disabling ZOH while keeping real `Δt` causes catastrophic degradation (`-74.0%` on `A2`, `-66.9%` on `A3`) due to cross-domain sampling-interval mismatch (`10s` in `MATR/HUST` vs `60s` in `CALCE/Tongji` vs `120s` in `SNL`). Flattening `Δt` removes that sampling-rate mismatch (`+6.13%` on `A2`, `+3.91%` on `A3`).
   - **Intra-cycle order sensitivity**: Jointly permuting interior tokens within each step (preserving boundaries & endpoints, 5 fixed seeds, metrics computed per seed before averaging) degrades `A1` by `+0.000415` (`+61%`) and `A3` by `+0.000482` (`+74%`), confirming strong reliance on authentic intra-cycle temporal order.
2. **Stage 2 (`A4` Lock-In & Complete 2×2 Factorial Ablation)**:
   - **`A4 = Native Mamba2 (use_phys_time=False) + Zero-Shortcut Pure-Excitation Overpotential Aux (184,058 train / 178,804 infer params)`** achieves **Cell Change MSE = `0.000612`** (`s42 = 0.000614`, `s2024 = 0.000612`), **Point Change MSE = `0.000732`**, **Point MAPE = `1.9553%`**, **Point MAE = `0.01787`**, and **MacroDS MSE = `0.000554`** (`s42 = 0.000569`, `s2024 = 0.000540`).
   - Removing linear `Δt` scaling completely eliminates the `A3` MacroDS reversal and yields statistically significant paired Cluster Bootstrap gains over `A1` (`+9.69%`, 95% CI `[+0.63%, +18.12%]`, `p = 98.3%`), `A2` (`+11.15%`, CI `[+0.86%, +20.62%]`, `p = 98.5%`), `A0` (`+21.15%`, CI `[+1.91%, +35.55%]`, `p = 98.5%`), and `M0` (`+15.20%`, CI `[+3.09%, +26.76%]`, `p = 99.2%`).
3. **Stage 3 (`BatteryMFormer-Full-V10` Official Full Strong Baseline)**:
   - Reproduced verbatim from `Ruifeng-Tan/BatteryMFormer` (commit `febe174032ad4861fa057b9af23f5bcee8a8fb77`) with real `Qwen3_total.pkl` embeddings (100% 761-cell coverage), dual-view Temporal + SOC encoding, Meta Degradation Pattern Memory (`64` slots, `k_dim=512`, `top_k=2`), `lambda_recovery=100`, `lambda_mem=10`, official `1..100` multi-prefix training (`57,800` samples/epoch), and exact Li-ion `seed2024` hyperparameters (`24,422,675` training params / `5,126,025` inference params).
   - On identical V10 `VAL_183` at `S={10,25,50,100}` (un-normalized `pred*0.2+0.8`, zero extra anchor recalibration), `BatteryMFormer-Full-V10` achieves **Cell Change MSE = `0.000836`**, **Point Change MSE = `0.000861`**, **Point MAPE = `2.1644%`**, **Point MAE = `0.01983`**, **MacroDS MSE = `0.000782`**.
   - **`A4` outperforms `BatteryMFormer-Full-V10` by `+26.76%` on Cell Change MSE** (95% Cluster Bootstrap CI **`[+15.75%, +36.09%]`**, `p = 99.99%`, improving `66.7%` of cells), `-0.2091 pp` on Point MAPE, and `-29.2%` on MacroDS MSE, using **133× fewer training parameters**, **29× fewer inference parameters**, and **zero offline LLM embeddings**.

---

## Stage 1: Zero-Retraining Failure Attribution on Frozen `A0–A3`

### 1.0 Frozen Checkpoint Verification & Inference Latency

All 8 historical checkpoints (`A0–A3`, `seed={42, 2024}`) matched saved `VAL_183` predictions within FP32 Triton kernel tolerance (`max|diff| <= 1.00e-5`; see `stage1_0_frozen_verification.csv`):

| Arm | Train Params | Infer Params | Max `|diff|` vs Saved | VAL Infer Time (732 pairs) | Latency / pair | Peak Infer VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `A0` (Dilated CNN) | 178,388 | 178,388 | `0.00e+00` | 317.9 ms | 0.43 ms | 2,795 MB |
| `A1` (Native Mamba2) | 178,804 | 178,804 | `1.91e-06` | 766.7 ms | 1.05 ms | 9,564 MB |
| `A2` (PhysTime ZOH) | 178,804 | 178,804 | `9.60e-06` | 805.1 ms | 1.10 ms | 10,278 MB |
| `A3` (PhysTime ZOH + Aux) | 184,058 | 178,804 | `1.00e-05` | 806.2 ms | 1.10 ms | 10,280 MB |

### 1.1 `A3` MacroDS Reversal Attribution

Global `CellChg MSE` weights domains by cell count (`N_d / 183`), whereas `MacroDS MSE` weights all 7 validation domains equally (`1 / 7 = 14.29%`). Full decomposition (`stage1_1_domain_contributions.csv`):

| Dataset | `N` | Global Wt | Macro Wt | `A1` MSE | `A2` MSE | `A3` MSE | `A3 - A2` | Global Contrib | Macro Contrib | Aux vRMSE (mV) | Med `Δt` (s) | 5-Basis Cond |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CALCE` | 4 | 2.19% | 14.29% | 0.000248 | 0.000222 | **0.000799** | **+0.000577** | +0.000013 | **+0.000082** | **109.1** | 60.0 | 124.1 |
| `HUST` | 18 | 9.84% | 14.29% | 0.000967 | 0.000983 | 0.001054 | +0.000070 | +0.000007 | +0.000010 | 27.4 | 10.0 | 40.1 |
| `ISU_ILCC` | 44 | 24.04% | 14.29% | 0.000871 | 0.000863 | 0.000830 | -0.000032 | -0.000008 | -0.000005 | 11.1 | 20.0 | 63.9 |
| `MATR` | 36 | 19.67% | 14.29% | 0.000383 | 0.000403 | 0.000416 | +0.000013 | +0.000003 | +0.000002 | 26.3 | 10.0 | 49.1 |
| `SNL` | 10 | 5.46% | 14.29% | 0.000255 | 0.000277 | 0.000251 | -0.000026 | -0.000001 | -0.000004 | 83.7 | 120.0 | 564.6 |
| `Stanford_2` | 41 | 22.40% | 14.29% | 0.001033 | 0.001071 | **0.000834** | **-0.000237** | **-0.000053** | -0.000034 | 17.2 | 46.4 | 129.6 |
| `Tongji` | 30 | 16.39% | 14.29% | 0.000290 | 0.000280 | 0.000291 | +0.000010 | +0.000002 | +0.000001 | 31.2 | 60.0 | 118.6 |

- **CALCE 4-cell deep dive** (`stage1_1_per_cell_decomposition.csv`, `stage1_1_focus_calce_hust_tongji.csv`):
  - All 4 CALCE cells (`CX2_34/36/37/38`) degraded sharply under `A3` vs `A2`, concentrated overwhelmingly in **`A3 seed=42`** (`CX2_34: 0.001701 vs 0.000245 in s2024`; `CX2_36: 0.001809 vs 0.000392`) and most acutely at **`S=10`** (`CX2_34 A3_S10=0.001856` vs `A2_S10=0.000227`).
  - `CALCE` has by far the worst auxiliary voltage error (`109.1 mV`), and across all 7 domains `Spearman(A3-A2, aux_vRMSE) = +0.6429` (cell-level Spearman `+0.2092`), whereas raw `Δt` (`-0.1071`) and 5-basis condition number (`-0.4286`) do not positively correlate with `A3-A2` degradation on their own.
  - Critically, when `use_phys_time` is turned off in `A4`, `CALCE` drops from `0.000799 -> 0.000442` and `HUST` drops from `0.001054 -> 0.000919`, showing it was the **interaction** between high-error auxiliary gradients and `phys_time` scaling that destabilized `CALCE` & `HUST`.

### 1.2 Linear Physical Polarization vs Nonlinear Residual (`A3`)

Frozen `A3` pure-excitation aux forward (`η_k` zeroed & masked) over `3,105,533` active supervised points (`|i| >= 0.05 C`, `step ∈ {0, 2}`) and `179,458` separate unsupervised rest points (`stage1_2_aux_decomposition.csv`, `stage1_2_r_coeff_stats.csv`):

| Seed | Scope | `η_lin` RMS (mV) | `η_nl` RMS (mV) | `E[η_lin²]` (`V²`) | `E[η_nl²]` (`V²`) | `2E[η_lin·η_nl]` | Full RMSE (mV) | Linear-Only RMSE | Nonlinear-Only RMSE | Zero-Pred RMSE | `|ε_θ| >= 95mV` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | Active (pt-wt) | 210.6 | 43.4 | 0.04437 | 0.00189 | -0.01314 | **34.16** | **58.92** | 211.68 | 184.33 | 3.77% |
| 2024 | Active (pt-wt) | 211.5 | 43.9 | 0.04471 | 0.00192 | -0.01323 | **35.98** | **59.21** | 212.13 | 184.33 | 5.12% |
| 42 | Charge active | 198.7 | 46.7 | 0.03949 | 0.00218 | -0.01413 | 27.13 | 57.81 | 200.95 | 173.42 | 7.06% |
| 42 | Discharge active | 222.1 | 39.8 | 0.04933 | 0.00159 | -0.01213 | 40.06 | 60.03 | 222.06 | 194.81 | 0.42% |
| 42 | Unsupervised Rest | 38.0 | 69.0 | 0.00144 | 0.00476 | +0.00121 | 143.82 | 150.07 | 139.87 | — | 4.42% |
| 2024 | Unsupervised Rest | 33.4 | 69.6 | 0.00112 | 0.00484 | -0.00030 | 142.19 | 150.94 | 142.63 | — | 37.30% |

- **Cell-equal active RMSE**: `s42: Full=34.58 mV, LinOnly=58.81 mV, NLOnly=199.13 mV`; `s2024: Full=35.46 mV, LinOnly=59.26 mV, NLOnly=199.45 mV`.
- **Verdict on physics usage vs identifiability**: `A3` **genuinely uses the fixed linear polarization basis** for primary voltage reconstruction (`E[η_lin²]` is **23×** `E[η_nl²]`; linear-only cuts RMSE by **68%** from `184.3 -> 58.9 mV`, while `ε_θ` acts as a modest bounded nonlinear residual). However, `R_0..R_4` show fast-timescale trade-off across seeds (`R0_ohmic` mean `0.067 V/C` in `s42` vs `0.104 V/C` in `s2024`, offset by `R1_10s` `0.037` vs `0.012`), despite high cross-seed rank/linear correlations (`r = 0.86–0.95`). Therefore, we **do NOT claim unique individual `R_0..R_4` identifiability** — only that the aggregate linear polarization representation is genuinely learned and transfers to SOH prediction.

### 1.3 Physics-Time Step Failure Attribution (`A2 / A3`)

- **Internal state-space statistics** (`stage1_3_phystime_layer_head_stats.csv`, `stage1_3_phystime_domain_stats.csv`):
  - `dt_eff == 50.0` clip hit rate is essentially zero (`0.00%–0.01%`), and zero-step rate is only `0.56%` (almost all first-token `pos==0`).
  - However, memory retention `exp(A·dt_eff)` shows severe seed/layer sensitivity (`s2024 L0` has `14.1%–17.3%` of tokens with `exp(A·dt_eff) < 0.01`), because raw `Δt` varies by **12× across domains** (`10s` in MATR/HUST vs `60s` in CALCE/Tongji vs `120s` in SNL).
- **Fixed-weight 2×2 mechanism intervention** (`stage1_3_intervention_2x2.csv`, `stage1_3_intervention_bootstrap.csv`; sensitivity diagnostic only, NOT formal model scores):

| Arm | Intervention (`dt_mode`, `ZOH`) | Cell MSE | vs Original (`rel%`) | 95% Cluster Bootstrap CI |
|---|---|---:|---:|---:|
| `A2` | Real `Δt`, ZOH On (Original) | 0.000689 | — | — |
| `A2` | Real `Δt`, ZOH Off | 0.001199 | **-73.99%** | `[-116.10%, -42.85%]` |
| `A2` | Fixed `32.286s` (keep `dt==0`), ZOH On | 0.000647 | +6.13% | `[-3.42%, +13.89%]` |
| `A2` | Fixed `32.286s` (keep `dt==0`), ZOH Off | 0.000702 | -1.89% | `[-14.07%, +6.94%]` |
| `A2` | All valid flattened `32.286s`, ZOH On (hist) | 0.000646 | +6.22% | `[-3.56%, +14.16%]` |
| `A3` | Real `Δt`, ZOH On (Original) | 0.000651 | — | — |
| `A3` | Real `Δt`, ZOH Off | 0.001086 | **-66.93%** | `[-106.07%, -34.39%]` |
| `A3` | Fixed `32.286s` (keep `dt==0`), ZOH On | 0.000625 | +3.91% | `[-5.11%, +11.75%]` |
| `A3` | Fixed `32.286s` (keep `dt==0`), ZOH Off | 0.000689 | -5.85% | `[-18.32%, +5.35%]` |
| `A3` | All valid flattened `32.286s`, ZOH On (hist) | 0.000626 | +3.81% | `[-5.24%, +11.67%]` |

- **Root Cause**: Zero-step handling is irrelevant (`0.000647 vs 0.000646`). ZOH is strictly required to prevent state explosion whenever real `Δt` is multiplied into `dt_eff` (`-74%` when turned off). The failure of `use_phys_time=True` comes directly from **cross-domain sampling-interval scale mismatch** when raw `Δt` linearly multiplies `dt_eff` inside the SSM scan.

### 1.4 Single-Cycle Order Sensitivity (`A1 / A3`)

Keeping step boundaries and step first/last tokens fixed while jointly permuting interior tokens (all channels & masks moved together; 5 fixed seeds `101..105`, metrics evaluated per seed before averaging; `stage1_4_order_sensitivity.csv`):
- **`A1`**: `orig = 0.000678` -> `perm = 0.001093 ± 0.000085` (**`Δ = +0.000415`, `+61.2%` worse**).
- **`A3`**: `orig = 0.000650` -> `perm = 0.001133 ± 0.000185` (**`Δ = +0.000482`, `+74.2%` worse**).
- Note: Permuting interior tokens with fixed time slots breaks excitation–response consistency, confirming both models exploit authentic chronological waveform structure rather than bag-of-points statistics.

---

## Stage 2: `A4` Lock-In & Complete 2×2 Factorial Ablation

All pre-training gates passed with `0.00e+00` discrepancy (`stage2_a4_summary.json`): exact parameter parity with `A3` (`184,058` train / `178,804` infer), bit-identical initialization with `A3` across seeds `42 & 2024`, exact trunk equivalence with `A1`, zero right-pad pollution, zero causal leakage, and zero aux `η` shortcut.

### 2×2 Factorial Table (`VAL_183`, 2-Seed Mean)

| Arm | `use_phys_time` | `use_aux` | Cell MSE (Mean) | `s42` / `s2024` | Point MAPE | MacroDS MSE | `s42` / `s2024` MacroDS |
|---|:---:|:---:|---:|---|---:|---:|---|
| `A1` | Off | Off | 0.000678 | `0.000622 / 0.000734` | 2.0406% | 0.000578 | `0.000530 / 0.000626` |
| `A2` | On | Off | 0.000689 | `0.000633 / 0.000746` | 2.0570% | 0.000586 | `0.000536 / 0.000635` |
| **`A4`** | **Off** | **On** | **0.000612** | **`0.000614 / 0.000612`** | **1.9553%** | **0.000554** | **`0.000569 / 0.000540`** |
| `A3` | On | On | 0.000651 | `0.000632 / 0.000669` | 1.9978% | 0.000639 | `0.000678 / 0.000600` |

- **Main & Interaction Effects** (negative = lower error = better):
  - **Auxiliary voltage supervision (`aux`) main effect**: `Cell MSE = -0.0000521` (strong, consistent improvement), `Point MAPE = -0.0723 pp`.
  - **Linear physics-time (`phys_time`) main effect**: `Cell MSE = +0.0000247` (**consistently harmful**), `MacroDS MSE = +0.0000462` (**harmful**), `Point MAPE = +0.0294 pp`.
  - **Interaction (`phys_time × aux`)**: `Cell MSE = +0.0000265`, `MacroDS MSE = +0.0000770` — negative synergy where `phys_time` actively degrades the gains of auxiliary supervision.
- **Paired Cluster Bootstrap (`n=10,000` over aging conditions)**:
  - **`A4 vs A1`**: **`+9.69%`**, 95% CI **`[+0.63%, +18.12%]`**, `p = 98.3%` (**statistically significant**).
  - **`A4 vs A2`**: **`+11.15%`**, 95% CI **`[+0.86%, +20.62%]`**, `p = 98.5%` (**statistically significant**).
  - **`A4 vs A3`**: **`+5.88%`**, 95% CI `[-0.64%, +11.53%]`, `p = 96.4%`.
  - `A4` pure-excitation aux validation RMSE: `33.33 mV` (`s42`, LinOnly `58.37 mV`) and `35.17 mV` (`s2024`, LinOnly `59.09 mV`).

---

## Stage 3: Full Official `BatteryMFormer-Full-V10` Reproduction Receipt

- **Official Source**: `https://github.com/Ruifeng-Tan/BatteryMFormer`, commit `febe174032ad4861fa057b9af23f5bcee8a8fb77`, paper `https://arxiv.org/abs/2605.27044`.
- **Naming**: Designated **`BatteryMFormer-Full-V10`** — full official architecture reproduced on the exact V10 `Train_578 -> VAL_183` split (NOT claiming reproduction of the paper's V11 benchmark).
- **Fidelity**: Verbatim official `models/BatteryMFormer.py`, `layers/`, `utils/`, real official `Qwen3_total.pkl` (`1,024d`, 100% coverage of all `761` cells, zero future SOH/EOL leakage), Meta Degradation Pattern Memory (`num_slots=64, k_dim=512, top_k=2`), `lambda_recovery=100`, `lambda_mem=10`, `lambda_life_loss=0`, `lr=1.5e-4`, `batch_size=128`, `dropout=0.2`, `weight_decay=0`, `train_epochs=300`, `patience=30`, `lradj=constant`, `charge_discharge_length=300`, `pred_len=5000`.
- **Protocol Difference (Explicitly Disclosed)**: Following official `Dataset_SOH_Forecasting`, `BatteryMFormer-Full-V10` trains on all `1..100` prefixes (`57,800` samples/epoch vs `2,312` samples/epoch for IntraMamba) and uses official `VAL` `val_mape` early stopping (`patience=30`), whereas IntraMamba uses fixed 60-epoch training without VAL early stopping. `Test_171` was **completely disabled** (`test_accessed = False`). Single-GPU RTX A6000 used BF16 autocast with FP32 loss/metrics (official multi-GPU `accelerate` not installed; exact `batch_size=128`).
- **Offline Qwen3 Cost & Network Size**: Precomputed `Qwen3_total.pkl` (`4.7 MB`, offline Qwen3-Embedding 1024d, zero online LLM cost); prediction network = **`24,422,675` total training params** (`5,126,025` active inference params + `19,296,650` train-only trajectory encoder/decoder/life-predictor params).
- **Training Runs**:
  - `seed=42`: best epoch `12 / 42` (`18,984` steps, `1,016.7 s`), `VAL_183` (`S={10,25,50,100}`): `Cell MSE = 0.000850`, `PtMAPE = 2.1451%`, `MacroDS = 0.000746`.
  - `seed=2024`: best epoch `29 / 59` (`26,668` steps, `1,580.1 s`), `VAL_183` (`S={10,25,50,100}`): `Cell MSE = 0.000823`, `PtMAPE = 2.1838%`, `MacroDS = 0.000818`.

---

## Stage 4: Unified 9-Model Benchmark (`VAL_183`, `S = {10, 25, 50, 100}`, 2-Seed Mean)

### 4.1 Overall Performance & Compute Cost (`unified_summary.csv`)

| Model | Train Params | Infer Params | Cell Chg MSE | Pt Chg MSE | Pt RMSE | Cell MAE | Pt MAE | Cell MAPE | Pt MAPE | MacroDS MSE | `s42 / s2024` Cell MSE | Train Time | Infer Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `CE0` | 11,524 | 11,524 | 0.000825 | 0.000904 | 0.03006 | 0.01824 | 0.02036 | 2.0405% | 2.2283% | 0.000692 | `0.000823 / 0.000828` | — | — |
| `Arm B` | 12,456 | 12,456 | 0.000788 | 0.000843 | 0.02903 | 0.01786 | 0.01979 | 1.9932% | 2.1570% | 0.000671 | `0.000786 / 0.000790` | — | — |
| `BatteryMFormer-Full-V10` | 24,422,675 | 5,126,025 | 0.000836 | 0.000861 | 0.02935 | 0.01909 | 0.01983 | 2.1277% | 2.1644% | 0.000782 | `0.000850 / 0.000823` | 1,298 s | 512 ms |
| `M0` | 147,574 | 147,574 | 0.000723 | 0.000851 | 0.02917 | 0.01663 | 0.01904 | 1.8550% | 2.0817% | 0.000621 | `0.000703 / 0.000741` | 77 s | — |
| `A0` (Dilated CNN) | 178,388 | 178,388 | 0.000777 | 0.000903 | 0.03004 | 0.01634 | 0.01862 | 1.8241% | 2.0394% | 0.000641 | `0.000818 / 0.000736` | 184 s | 318 ms |
| `A1` (Native Mamba2) | 178,804 | 178,804 | 0.000678 | 0.000834 | 0.02887 | 0.01582 | 0.01864 | 1.7686% | 2.0406% | 0.000578 | `0.000622 / 0.000734` | 418 s | 767 ms |
| `A2` (PhysTime ZOH) | 178,804 | 178,804 | 0.000689 | 0.000844 | 0.02905 | 0.01595 | 0.01879 | 1.7828% | 2.0570% | 0.000586 | `0.000633 / 0.000746` | 447 s | 805 ms |
| `A3` (PhysTime ZOH + Aux) | 184,058 | 178,804 | 0.000651 | 0.000780 | 0.02793 | 0.01575 | 0.01823 | 1.7644% | 1.9978% | 0.000639 | `0.000632 / 0.000669` | 923 s | 806 ms |
| **`A4` (Native Mamba2 + Aux)** | **184,058** | **178,804** | **0.000612** | **0.000732** | **0.02707** | **0.01536** | **0.01787** | **1.7193%** | **1.9553%** | **0.000554** | **`0.000614 / 0.000612`** | **901 s** | **855 ms** |

### 4.2 Per-Prefix Cell Change MSE

| Model | `S = 10` | `S = 25` | `S = 50` | `S = 100` | `ALL_S` |
|---|---:|---:|---:|---:|---:|
| `CE0` | 0.000936 | 0.000789 | 0.000801 | 0.000788 | 0.000825 |
| `Arm B` | 0.000845 | 0.000773 | 0.000791 | 0.000759 | 0.000788 |
| `BatteryMFormer-Full-V10` | 0.000839 | 0.000812 | 0.000842 | 0.000874 | 0.000836 |
| `M0` | 0.000775 | 0.000747 | 0.000731 | 0.000656 | 0.000723 |
| `A1` | 0.000719 | 0.000690 | 0.000664 | 0.000660 | 0.000678 |
| `A3` | 0.000672 | 0.000657 | 0.000628 | 0.000664 | 0.000651 |
| **`A4`** | **0.000650** | **0.000609** | **0.000595** | **0.000615** | **0.000612** |

### 4.3 Per-Dataset Cell Change MSE (`unified_by_dataset.csv`)

| Dataset | `CE0` | `Arm B` | `M0` | `A0` | `A1` | `A2` | `A3` | **`A4`** | `BMF-Full-V10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CALCE` | 0.000286 | 0.000291 | 0.000305 | 0.000271 | 0.000248 | 0.000222 | 0.000799 | 0.000442 | 0.000787 |
| `HUST` | 0.001051 | 0.000877 | 0.000905 | 0.000912 | 0.000967 | 0.000983 | 0.001054 | 0.000919 | 0.000919 |
| `ISU_ILCC` | 0.001179 | 0.001099 | 0.000867 | 0.000849 | 0.000870 | 0.000862 | 0.000830 | 0.000860 | 0.001032 |
| `MATR` | 0.000795 | 0.000740 | 0.000769 | 0.000336 | 0.000383 | 0.000403 | 0.000416 | 0.000421 | 0.000593 |
| `SNL` | 0.000306 | 0.000477 | 0.000325 | 0.000280 | 0.000255 | 0.000277 | 0.000251 | **0.000220** | 0.000551 |
| `Stanford_2` | 0.000970 | 0.000999 | 0.000947 | 0.001578 | 0.001033 | 0.001071 | 0.000834 | **0.000731** | 0.001212 |
| `Tongji` | 0.000256 | 0.000218 | 0.000225 | 0.000259 | 0.000288 | 0.000281 | 0.000289 | 0.000287 | 0.000379 |

### 4.4 Fixed-Horizon Decomposition at `S = 100, h = 500` (`n = 102` cells, `unified_horizons.csv`)

| Model | Total MSE | Between-Domain Bias MSE | Within-Domain MSE | Within-Domain Spearman `rho` |
|---|---:|---:|---:|---:|
| `CE0` | 0.001120 | 0.000310 | 0.000811 | 0.2659 |
| `Arm B` | 0.001178 | 0.000285 | 0.000893 | 0.2419 |
| `BatteryMFormer-Full-V10` | 0.001230 | 0.000273 | 0.000958 | 0.2435 |
| `M0` | 0.000878 | 0.000324 | 0.000554 | 0.4437 |
| `A1` | 0.000763 | 0.000349 | 0.000414 | **0.6391** |
| `A3` | 0.000687 | 0.000292 | 0.000394 | 0.6039 |
| **`A4`** | **0.000674** | **0.000281** | **0.000393** | **0.6161** |

### 4.5 Paired Cluster Bootstrap 95% CIs (`n = 10,000`, `unified_paired_bootstrap.csv`)

| Comparison (`Cand vs Base`) | Base MSE | Cand MSE | Rel Imp (`%`) | 95% Cluster CI (`%`) | `P(Imp > 0)` | Improved Cells |
|---|---:|---:|---:|---:|---:|---:|
| **`A4 vs BatteryMFormer-Full-V10`** | 0.000836 | 0.000612 | **+26.76%** | **`[+15.75%, +36.09%]`** | **99.99%** | 66.7% |
| **`A4 vs CE0`** | 0.000822 | 0.000612 | **+25.53%** | **`[+13.58%, +36.53%]`** | **100.00%** | 61.8% |
| **`A4 vs Arm B`** | 0.000786 | 0.000612 | **+22.06%** | **`[+8.86%, +33.53%]`** | **99.92%** | 62.8% |
| **`A4 vs A0`** | 0.000777 | 0.000612 | **+21.15%** | **`[+1.91%, +35.55%]`** | **98.45%** | 44.3% |
| **`A4 vs M0`** | 0.000722 | 0.000612 | **+15.20%** | **`[+3.09%, +26.76%]`** | **99.22%** | 54.6% |
| **`A4 vs A2`** | 0.000689 | 0.000612 | **+11.15%** | **`[+0.86%, +20.62%]`** | **98.46%** | 52.5% |
| **`A4 vs A1`** | 0.000678 | 0.000612 | **+9.69%** | **`[+0.63%, +18.12%]`** | **98.29%** | 53.6% |
| `A4 vs A3` | 0.000651 | 0.000612 | +5.88% | `[-0.64%, +11.53%]` | 96.36% | 55.7% |

---

## Final Lock-In Verdict

- **Locked Production Architecture**: **`A4` (Native 2-Layer Official Intra-Cycle Mamba2 + Zero-Shortcut Pure-Excitation Overpotential Auxiliary Supervision + Certified Anchor/B3 Decoder, 184k train / 179k infer params)**.
- **Decisive Scientific Conclusion**:
  1. Single-cycle continuous Mamba2 (`A1`) significantly improves over dilated CNN (`A0`) and cross-cycle aggregated baselines (`M0`, `Arm B`, `CE0`).
  2. Zero-shortcut pure-excitation linear+residual overpotential supervision (`A4`) provides a statistically significant, seed-stable, cross-domain improvement (`+9.69%` over `A1`, CI `[+0.63%, +18.12%]`), genuinely driven by the fixed physical polarization basis rather than a black-box residual.
  3. Linear raw-`Δt` scaling inside the SSM scan (`A2/A3`) is **retired** — it introduces cross-domain sampling-rate mismatch and destabilizes MacroDS error.
  4. Against the full official **`BatteryMFormer-Full-V10`** baseline (`24.4M` train / `5.1M` infer params + `Qwen3_total.pkl`), **`A4`** wins decisively (`+26.76%` Cell Change MSE, CI `[+15.75%, +36.09%]`, `p = 99.99%`, `-0.21 pp` Point MAPE, `+0.37` higher `h=500` within-domain Spearman) at **1/29th the inference parameter budget**.
