# Bi-Role PR-Mamba — Phase 0-R Audit & Phase 1 Pre-Registration

- **Final Verdict**: **PHASE0R_READY — STOP**
- **Data Baseline Lock**: `BatteryLife V10` (`D:/develop/patchtst/BatteryLife/dataset`) with **`V10_reconstructed_soh`** labels (**explicitly NOT V11 `processed_SOH`**; no V11 equivalence is claimed).
- **Split Lock**: `Liion_split_seed2024.json` (raw SHA-256 `cafd92498f2126e0b12bb61817b23daa3c5beb94b86ab873429983ab13cdf491`, LF-norm `cafd92498f2126e0b12bb61817b23daa3c5beb94b86ab873429983ab13cdf491`), manifest SHA-256 `f1daafa6345f1a6369aa029980dc1c60d471e1d20f496640d0f72d9a9e76b54b`.
- **Eligible Phase 1 Cohort**: **`932`** unique batteries (`train=578`, `val=183`, `test=171`), 0 duplicate PKL hashes, 0 condition/battery leakage, 100% `Qwen3_total.pkl` coverage, 100% exact `cycle_number=100` coverage.

## 0. Phase 0-R Gate Verdict Matrix

| Requirement | Gate | Status | Quantitative Evidence |
|---|---|---|---|
| R1 | Manifest, hashes, condition exclusivity & missing breakdown | **PASS** | `MICH_EXP=9/0/3`, `XJTU=15/8/0`; 3 `Stanford_Ref` dupes dropped; 9 `Tongji1 eol<=100` dropped; 0 overlap, 0 dup hashes |
| R2 | Unified `V10_reconstructed_soh`, `Q_label`, `Q_nom` & units | **PASS** | Units `V,A,Ah,s` verified on all 932 cells; `Q_label = Q_nom * DoD`; `RWTH=1.85*0.6`; no V11 claim |
| R3 | True `cycle_number` fix, 9 fallbacks, E2E B0/S1 tampering | **PASS** | Fixed 101 shifted-prefix cells; 9 fallbacks all `eol<=100`; E2E tampering `max_diff=0.0` across 33 cases |
| R4 | Individual `dV_charge`/`dV_discharge` (`train` gate basis) | **PASS** | `dV_charge` & `dV_discharge` both pass `train`-only gate; `E` confounding reported separately (`vetoes_d=False`) |
| R5 | Causal B0 interface & strict `S1-FUSE == S1-IntraΔ` `[R,d]` lock | **PASS** | Causal B0 `soh_input`/`CE`/`EE` + `Qwen3_total.pkl` 100% (932/932); `S1-FUSE`/`S1-IntraΔ` strictly exclude `E` |
| R6 | Phase 1 Pre-Registration (5 arms x 2 seeds + `Intra-CONDITIONAL-GO` + SSD) | **PASS** | Decoupled `Intra-GO`/`Intra-CONDITIONAL-GO` vs `Bi-GO`; inherited SSD FP64 `max_err=7.11e-15` |

## 1. Fixed Split Manifest, Hashes, Missing Distribution & Filtered Cohort

- **PCSA Commit**: `9c40ceab2d0e7520d3916c77034a0198becac432` | **Official `BatteryMFormer` Commit**: `febe174032ad4861fa057b9af23f5bcee8a8fb77`
- **Split File**: `baselines/BatteryMFormer/data_provider/split_json/pure_ood/Liion_split_seed2024.json` (`979` raw entries: `614 train / 191 val / 174 test`; SHA-256 raw `cafd92498f2126e0b12bb61817b23daa3c5beb94b86ab873429983ab13cdf491`).
- **Qwen3 Condition Embeddings**: `../third_party/BatteryMFormer/data_provider/prompt_embeddings/Qwen3_total.pkl` (SHA-256 `1a35163ba95947a10725ccbf721194dfa06b63752fc5c36e278a81ac6f85368f`).
- **Manifest File SHA-256**: `f1daafa6345f1a6369aa029980dc1c60d471e1d20f496640d0f72d9a9e76b54b` (`split_manifest.csv`).
- **Mutual Exclusivity Checks**:
  - Battery overlap (`train∩val`, `train∩test`, `val∩test`): `0, 0, 0` (**0**).
  - JSON condition ID overlap: `0, 0, 0` (**0**, total 470 conditions: 282 / 94 / 94).
  - `name2agingConditionID` overlap: `0, 0, 0` (**0**).
- **Exact Exclusions from 979 Split Cells -> Eligible Cohort (`932` cells)**:
  - Missing from local V10 (`35` cells): **`MICH_EXP` = 9/0/3** (total 12), **`XJTU` = 15/8/0** (total 23).
  - Duplicate alias excluded (`3` cells): `Stanford_Nova_Regular_Ref_{100,101,102}.pkl` (`3/0/0` in `train`), whose mapped V10 files share identical PKL SHA-256 with `Stanford_Nova_Regular_{100,101,102}.pkl` already in `train` (`duplicate_pkl_sha256` among eligible = `0`).
  - `V10_reconstructed_soh` short-life excluded (`9` cells): `Tongji1_CY25-1_1--{1..9}.pkl` (`9/0/0` in `train`, `v10_eol_cycle_number = 18..29 <= 100`).

### 1.1 Final Eligible Sub-Dataset Composition (`932` cells = `578 train / 183 val / 171 test`)

| Dataset | Train | Val | Test | Total Eligible | Excluded / Missing Notes |
|---|---|---|---|---|---|
| `CALCE` | 5 | 4 | 4 | **13** | - |
| `HNEI` | 0 | 0 | 14 | **14** | - |
| `HUST` | 44 | 18 | 15 | **77** | - |
| `ISU_ILCC` | 142 | 44 | 53 | **239** | - |
| `MATR` | 103 | 36 | 30 | **169** | - |
| `MICH` | 30 | 0 | 10 | **40** | missing MICH_EXP 9/0/3 |
| `RWTH` | 48 | 0 | 0 | **48** | - |
| `SNL` | 34 | 10 | 6 | **50** | 2 SNL_35C train end at 0.818/0.814 retained without extrap |
| `Stanford_2` | 101 | 41 | 39 | **181** | 3 Stanford_Ref train aliases excluded |
| `Tongji` | 69 | 30 | 0 | **99** | 9 Tongji1 eol<=100 train excluded |
| `UL_PUR` | 2 | 0 | 0 | **2** | - |
| `XJTU` | 0 | 0 | 0 | **0** | missing V10 15/8/0 |
| **TOTAL** | **578** | **183** | **171** | **932** | 35 missing V10 + 3 alias + 9 `eol<=100` |

## 2. Unified `V10_reconstructed_soh`, `Q_label`, `Q_nom` Provenance & Units

- **Version Statement**: All Phase 0-R and Phase 1 labels are **`V10_reconstructed_soh`** derived strictly from local V10 raw `.pkl` cycles. **We explicitly do NOT claim exact numerical parity with official HuggingFace `BatteryLife_Processed revision=v11`**, which differs by dataset completion (`MICH_EXP`/`XJTU`), `truncate_tail_rpt`, two-sided PCHIP smoothing, and extrapolated tails.
- **Denominator Formula**: `Q_label = Q_nom_used * DoD`, `DoD = SOC_interval[1] - SOC_interval[0]`. `RWTH` overrides `nominal_capacity_in_Ah` to `1.85 Ah` with `DoD = 0.6` (`Q_label = 1.11 Ah`), consistent with both `preprocess_RWTH.py:122` and `generate_soh.py:69`. `SNL_20-80` uses `3.2 * 0.6 = 1.92 Ah`; `ISU_ILCC` uses `0.25 * (1 - soc_start)`.
- **Physical Units Verification**: Verified `voltage_in_V` (V), `current_in_A` (A), `charge_capacity_in_Ah` (Ah), `discharge_capacity_in_Ah` (Ah), `time_in_s` (s) on `932/932` eligible cells.
- **Target Rules (`build_v10_reconstructed_soh_labels`)**: Causal Step-1 spike hold (`drop > 0.03`), array-position EOL truncation (`fixed_soh[k] <= 0.8`, fixing `generate_soh.py:124` off-by-1 `cycle_number` slice bug), and zero fabricated linear extrapolation for partial cells (`SNL_18650_LFP_35C_0-100_0.5-1C_{c,d}` retained up to last observed cycle `3342/3798`).

## 3. True `cycle_number` Fix, 9 Long-Distance Fallbacks & End-to-End Tampering Proof

### 3.1 `cycle_number` Misalignment Fix & 9 Fallback Anchor Inspection

- **Misalignment Fixed**: `align_prefix_by_cycle_number()` maps each cycle strictly to slot `cycle_number - 1` inside `[1..S]` rather than positional slicing `cycle_data[:S]`. In the eligible `932`-cell cohort, **`101` cells** (`CALCE_CX2_16`, `HUST_7-5`, and `Tongji` cells) previously suffered positional index 100 != `cycle_number 100` (e.g., `Tongji1_CY35-05_1--1` had `cycle_number=105` at positional index `99`; `CALCE_CX2_16` had `101`; `HUST_7-5` had `102`).
- **Eligible Anchor Coverage (`932` cells)**: Exact `cycle_number=100` coverage = **`932/932` (100.00%)**, fallbacks = **0**. On `train+val` eligible (`761` cells), `mean(a_100 - y_100_v10)` = **+0.000000**, MAE = **0.000000**, `|err| > 0.05` = **0.00%**.
- **Inspection of All 9 Long-Distance Fallbacks**: Every fallback cell belongs to `Tongji1_CY25-1_1--{1..9}` (raw cycle count `27..35`, `first_cn=2`, `anchor_cn=29..37`, fallback age `63..71`). All 9 fail before cycle 30 (`v10_eol_cycle_number = 18..29 <= 100`) and are **cleanly excluded** from the eligible cohort (`eligible_for_phase1=False`).

### 3.2 Non-Causal PCHIP Isolation & End-to-End Tampering Verification

- **PCHIP Isolation**: Neither `build_b0_causal_model_inputs` nor `build_s1_causal_model_inputs` loads `processed_SOH/` or calls PCHIP. Historical `soh_input` in B0 is rebuilt causally from aligned raw `discharge_capacity_in_Ah / Q_label` for `1 <= cycle_number <= S`.
- **End-to-End Future Tampering Test**: **PASS** (`33` cases across `11` cells covering all 11 datasets + `CALCE_CX2_16` + `HUST_7-5` at `S ∈ {20, 50, 100}`):
  - B0 causal input tensors (`curves`, `mask`, `soh_input`, `CE`, `EE`): `max_abs_diff = 0.0`
  - Official `BatteryMFormer.Model.eval()` output (with future `soh_trajectory`/`mask` corrupted too): `max_abs_diff = 0.0`
  - S1 series tensors (`S1-Base`, `S1-FUSE`, `S1-IntraΔ`, `S1-BiΔ`): `max_abs_diff = 0.0`, mask mismatches = `0`

## 4. Intra-Cycle `dV` (`train` Gate Basis) vs Separate `E` Confounding Report

### 4.1 `dV_charge` & `dV_discharge` (`train` Eligible Cohort, `n=578`)

| Feature (`train` gate basis) | Cycle Cov | Cell Cov | SOC RMS (Med) | SOC IQR (Med) | Fixed-SOC Std (Med) | Within-Cell IQR (Med) | Noise Proxy (`dv_step`) | SNR (`Within/Noise`) | Near-Const Ratio | Dataset `eta^2` | Fade `|r|` (Med) | Residual `1-r^2` (Med) | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dV_charge` | 0.998854 | 1.0 | 0.008658 | 0.007257 | 0.002084 | 0.00297 | 0.0003 | 9.9004 | 0.153979 | 0.62862 | 0.905922 | 0.179304 | **PASS** |
| `dV_discharge` | 0.998897 | 1.0 | 0.011143 | 0.007023 | 0.001948 | 0.002798 | 0.0003 | 9.3257 | 0.086505 | 0.623679 | 0.951094 | 0.095421 | **PASS** |

- **Interpretation**: Both `dV_charge` (`SNR=9.9004x`, `near_const=0.153979`) and `dV_discharge` (`SNR=9.3257x`, `near_const=0.086505`) strongly pass the `train` variability gate above measurement noise. While amplitude RMS correlates with within-cell capacity fade (`|r|=0.905922–0.951094`), `S1-IntraΔ` feeds full SOC-resolved `(t, u)` residual curves whose SOC-axis permutation control directly tests shape beyond scalar fade.

### 4.2 Cross-Cycle `E` Confounding Report (Strictly Decoupled — `vetoes_d = False`)

| Feature (`train` split) | Cycle Cov | Missing / TrueZero | Within-Cell IQR | Near-Const Ratio | Fade `|r|` | Dataset `eta^2` | Confounding Assessment | Vetoes `d`? |
|---|---|---|---|---|---|---|---|---|
| `c_rate_chg_mean` | 0.997907 | m=0.002093 / z=0.0 | 0.015662 | 0.00346 | 0.636409 | 0.946202 | `high_dataset_eta2` | No |
| `c_rate_dis_mean` | 0.997907 | m=0.002093 / z=0.0 | 0.000162 | 0.522491 | 0.227805 | 0.789816 | `high_near_constant;high_dataset_eta2` | No |
| `c_rate_dir_balanced` | 0.997907 | m=0.002093 / z=0.0 | 0.008101 | 0.013841 | 0.630525 | 0.910598 | `high_dataset_eta2` | No |
| `c_rate_asymmetry` | 0.997907 | m=0.002093 / z=1.7e-05 | 0.01125 | 0.00346 | 0.554317 | 0.37306 | `moderate_variability` | No |
| `throughput_ah` | 0.997907 | m=0.002093 / z=0.0 | 0.00782 | 0.00346 | 0.996879 | 0.966525 | `high_dataset_eta2;high_fade_collinearity` | No |
| `throughput_qnom` | 0.997907 | m=0.002093 / z=0.0 | 0.015067 | 0.00346 | 0.996879 | 0.600246 | `high_fade_collinearity` | No |
| `cc_cv_ratio_chg` | 0.997907 | m=0.002093 / z=0.003467 | 0.003082 | 0.029412 | 0.677967 | 0.729279 | `high_dataset_eta2` | No |
| `protocol_switch_flag` | 0.987024 | m=0.012976 / z=0.976862 | 0.0 | 0.963668 | 0.0 | 0.272425 | `high_near_constant` | No |

**Confounding Policy**: High `eta^2` (`0.95` on `c_rate_chg_mean`, `0.97` on `throughput_ah`), high fade collinearity (`0.997` on `throughput`), and near-constant `protocol_switch_flag` (`96.4%`) / `c_rate_dis_mean` (`52.6%`) are documented as **`E`-specific risks** for `S1-BiΔ` only; **they do NOT veto `d` or `S1-IntraΔ`**.

## 5. B0 Causal Input Interface & Strict S1 Arm Interface Lock

### 5.1 Retained Official B0 (`BatteryMFormer`) Causal Input Contract
- **Architecture**: `baselines/BatteryMFormer/models/BatteryMFormer.py` retained untouched.
- **Inputs (`build_b0_causal_model_inputs`)**:
  - `cycle_curve_data`: `[B, 100, 3, 300]` (`[V, I/Q_nom, Q]` on 150 chg + 150 dis SOC grid, aligned by true `cycle_number = slot + 1`).
  - `soc_input`: `[B, 100, 300]`, `curve_attn_mask`: `[B, 100]`.
  - `soh_input`: `[B, 100, 1]` **reconstructed strictly causally** from visible `cycle_number <= S` `Qd_max / Q_label` (`drop > 0.03` causal hold; ZERO PCHIP, ZERO `processed_SOH`!).
  - `cycle_level_features` (`[CE, EE]`): `[B, 100, 2]` computed causally from prefix curves.
  - `aging_condition_embedding`: `[B, 1, 1024]` from `Qwen3_total.pkl` (`100%` covered on all 932 eligible cells).

### 5.2 B0 vs S1 Information Interface Diff & Zero-Confounding `S1-FUSE` Lock

| Arm | Input Tensors | Uses `R`? | Uses `d`? | Uses `E`? | Uses `a_100` Anchor? | Uses `CE/EE/Qwen3`? | Role / Control Target |
|---|---|---|---|---|---|---|---|
| `B0` (`BatteryMFormer`) | `curves(V,I,Q), soc, causal soh_in, CE, EE, Qwen3` | Implicit (SOC curve) | No | Implicit (`CE, EE`) | Via `soh_in` | Yes (`CE, EE, Qwen3`) | Official baseline (causally reconstructed inputs) |
| `S1-Base` | `R, R_mask, physics_anchor` | Yes | **No** | **No** | Yes | No | Anchor + raw SOC-aligned baseline |
| `S1-FUSE` | `R, R_mask, d, d_mask, physics_anchor` | Yes | **Yes** | **No (STRICTLY EXCLUDED)** | Yes | No | Exact input & param-matched unstructured fusion control vs `S1-IntraΔ` |
| `S1-IntraΔ` | `R, R_mask, d, d_mask, physics_anchor` | Yes | **Yes** | **No (STRICTLY EXCLUDED)** | Yes | No | **Primary Verification Arm**: intra-cycle `d` routes Mamba2 `Δ_j` |
| `S1-BiΔ` | `R, R_mask, d, d_mask, E, E_mask, physics_anchor` | Yes | Yes | **Yes (ONLY ARM WITH `E`)** | Yes | No | **Incremental Arm**: adds cross-cycle `E` on cross-cycle `Δ_j` |

- **Strict Lock Enforced in Code (`select_s1_arm_inputs`)**: `S1-FUSE` and `S1-IntraΔ` share 100% identical `[R, d]` input dictionaries (verified by pytest) and matched trainable parameter budget, ensuring `S1-IntraΔ vs S1-FUSE` has **zero cross-cycle `E` confounding**.

## 6. Phase 1 Pre-Registration (5 Arms x 2 Seeds, Decoupled Gates)

- **Experiment Matrix**: 5 Arms (`B0`, `S1-Base`, `S1-FUSE`, `S1-IntraΔ`, `S1-BiΔ`) × **2 Seeds** (`42`, `2024`) on the locked `932`-cell `V10_reconstructed_soh` cohort (`578 train / 183 val / 171 test`).
- **Unified Training/Evaluation Head across S1**: All 4 S1 arms share identical readout/trajectory head, loss weighting, optimization schedule, and fixed `K=100` prefix evaluation.
- **Inherited Numerical Gate (PASS)**: Column-index `Δ_j` verified in FP64 (`atol=1e-10, rtol=1e-8`) across `selection_kernel()`, `dense_ssd()`, and `serial_ssd_reference()` (`max|K - serial| = 7.105e-15`).

### 6.1 Decoupled GO / NO-GO Decision Criteria

1. **Primary Verification Arm (`S1-IntraΔ` vs `S1-FUSE` & `S1-Base`)**:
   - **`Intra-GO`**: Official MAPE drop **>= 0.10 pp** AND Change MSE reduction **>= 5%**, same improvement sign on **both seeds** (`42, 2024`), fixed `K=100` does NOT degrade, AND SOC-axis permutation control degrades performance significantly.
   - **`Intra-CONDITIONAL-GO`** *(adjudication buffer)*: Change MSE reduction **>= 5%** AND Official MAPE drop in **`[0.05, 0.10) pp`**, same improvement sign on **both seeds**, fixed `K=100` does NOT degrade, AND SOC-axis permutation control degrades performance significantly -> **escalate to human decision** (prevents mechanical rejection when baseline MAPE is already low).
   - **`Intra-NO-GO`**: Otherwise.
2. **Incremental Verification Arm (`S1-BiΔ` vs `S1-IntraΔ`) — Independently Judged**:
   - **`Bi-GO`**: `S1-BiΔ` improves Official MAPE and Change MSE over `S1-IntraΔ` on **both seeds**, fixed `K=100` does NOT degrade, AND `E`-shuffle control degrades performance.
   - **`Bi-NO-GO`**: Otherwise. (**`Bi-NO-GO` MUST NOT veto `Intra-GO` or `Intra-CONDITIONAL-GO`.**)

**PHASE0R_READY — STOP**
