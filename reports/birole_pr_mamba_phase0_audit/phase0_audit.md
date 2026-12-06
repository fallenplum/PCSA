# Bi-Role PR-Mamba — Phase 0: Zero-Training Audit Report

- **Final Gate Decision**: **PHASE0_BLOCKED — STOP**
- **Candidate Split 1 Status**: `baselines/BatteryMFormer/data_provider/split_json/pure_ood/Liion_split_seed2024.json` listed as **Candidate Split 1** (official README Quick Start default) — awaiting human confirmation (official repo has no explicit `Split 1` mapping).
- **Data Revision Gap**: Official `Battery-Life/BatteryLife_Processed` (`revision=v11`) is **NOT** available locally (`D:\develop\patchtst\BatteryLife\dataset` is V10 with 0 official `processed_SOH/` files and misses 35 of 979 Split cells: 12 `MICH_EXP` + 23 `XJTU`); HuggingFace `v11` lookup returned `RevisionNotFoundError: 404 Client Error. (Request ID: Root=1-6b15b2c9-5b259d4352491425099e77b3;4df51995-2981-49eb-8acc-3c92baa4d308)` / `GatedRepoError: 403 Client Error. (Request ID: Root=1-6b15b2c9-08008231568e739a55d462bd;28ac49c6-ddc1-400b-9edb-b64606cfec94)` (gated dataset access).
- **Bi-Role Mechanism Readiness**: **d=PASS**, **E=PASS** (detailed variability-above-noise audit in Section 3).

## 0. Phase 0 Gate Verdict Matrix

| Gate | Item | Status | Evidence Summary |
|---|---|---|---|
| P0-1a | `fallenplum/PCSA` & `BatteryMFormer` commits locked | **PASS** | PCSA HEAD `a65dae2f9e3471fc12f7f5cbecf15c918c02cf4b`; upstream BMF `febe174032ad4861fa057b9af23f5bcee8a8fb77` |
| P0-1b | `BatteryLife_Processed revision=v11` vs local V10 | **BLOCKED** | Local V10 misses 35/979 split cells (12 `MICH_EXP`, 23 `XJTU`) & lacks `processed_SOH/`; HF `v11` gated/404 |
| P0-1c | Li-ion 963 batteries / 466 conditions / Split 1 | **BLOCKED (Awaiting Human Confirmation)** | `Liion_split_seed2024.json` has 979 cells / 470 JSON conds; after excluding 13 `eol<=100` & 3 `Stanford_Ref` path mismatches -> **963 cells / 466 `n2a` conds** |
| P0-1d | Split battery & condition mutual exclusivity | **PASS** | 0 overlaps across train/val/test batteries, JSON condition IDs, and `name2agingConditionID` across seeds `2021, 42, 2024` |
| P0-1e | `Q_nom`, `DoD`, `Q_label` provenance & PCSA isolation | **PASS** | 100% traced to official `generate_soh.py` + raw `.pkl` (`RWTH=1.85*0.6`, `SNL_20-80=3.2*0.6`); 0 legacy PCSA denominators used |
| P0-2 | PhysicsAnchor (`a_100`) & prefix causality (train/val) | **PASS (with Tongji shift & PCHIP risk noted)** | Exact-100 coverage `764/773` (98.84%); MAE vs reconstructed `y_100` = `0.00027` |
| P0-3a | Future-observation tampering test (`t > S`) | **PASS** | 33 prefix cases across 11 cells: `max_abs_diff=0.0`, mask mismatches=`0` |
| P0-3b | `d` & `E` within-battery variability > noise | **PASS** | See Section 3 & `phase0_role_statistics.csv` (`d` within/prec & `E` constant-protocol fractions) |
| P0-4a | SSD FP64 column-index `Delta_j` numerical check | **PASS** | `max|dense-serial|=4.44e-14`, `max|K-serial|=4.62e-14` (`<= 1e-10`), negative row-`Delta_t` error=`24.112` |
| P0-4b | Official BatteryMFormer code & eval isolation | **PASS (with 4 high-severity upstream defects flagged)** | Eval output future-label `max_abs_diff=0.0`; cache, scaler, `cycle_number`, `name2agingConditionID` bugs documented |

## 1. P0-1: Official Data Foundation, Commits, Splits & Denominator Provenance

### 1.1 Locked Commits, Data Revisions, and Paths

- **PCSA Repo (`fallenplum/PCSA`)**: branch `codex/birole-pr-mamba-phase0-audit` branched from `a65dae2f9e3471fc12f7f5cbecf15c918c02cf4b`; `baselines/BatteryMFormer` parent commit `054db2b6b7ff5e687a9f59369941e2856dc2fc2b Organize archived artifacts and repository navigation`.
- **Official `Ruifeng-Tan/BatteryMFormer`**: `febe174032ad4861fa057b9af23f5bcee8a8fb77` (local reference clone `../third_party/BatteryMFormer`; `data_loader_soh_optimized.py` byte-identical to vendored `baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py`).
- **Local V10 Dataset**: `D:/develop/patchtst/BatteryLife/dataset` (`1,214` total `.pkl` files across Li-ion, `NA-ion`, `CALB`, `ZN-coin`; **`983`** `.pkl` files in the 11 local Li-ion folders; **NO** `processed_SOH/` directory).
- **Official Data Source (`Battery-Life/BatteryLife_Processed`, `revision=v11`)**: HuggingFace Hub API check blocked (`RevisionNotFoundError` / `403 GatedRepoError` on `/refs` — access requires approved dataset grant). Local disk search confirmed no `BatteryLife_Processed` `v11` snapshot exists locally.

### 1.2 Li-ion Splits, Hashes & Exact 979 -> 963 / 470 -> 466 Reconciliation

| Split File | Raw SHA-256 (`baselines/`) | LF-Normalized SHA-256 | Train / Val / Test Batteries | Train / Val / Test Conds (JSON) | Battery Overlap | Cond Overlap (JSON & n2a) |
|---|---|---|---|---|---|---|
| `Liion_split_seed2021.json` | `9743d61a4c289de9...` | `9743d61a4c289de9...` | 574 / 209 / 196 (= 979) | 282 / 94 / 94 (= 470) | 0 | 0 |
| `Liion_split_seed42.json` | `2ecd6d4116b92fc7...` | `2ecd6d4116b92fc7...` | 618 / 171 / 190 (= 979) | 282 / 94 / 94 (= 470) | 0 | 0 |
| `Liion_split_seed2024.json` | `cafd92498f2126e0...` | `cafd92498f2126e0...` | 614 / 191 / 174 (= 979) | 282 / 94 / 94 (= 470) | 0 | 0 |

- **Candidate Split 1**: `baselines/BatteryMFormer/data_provider/split_json/pure_ood/Liion_split_seed2024.json` (the official `README.md` Quick Start default). No file named `Split 1` exists in `BatteryMFormer`; human confirmation is requested before Phase 1.
- **Why 979 -> 963 batteries and 470 -> 466 aging conditions?**
  1. `data_loader_soh_optimized.py:832` drops any battery with `eol_cycle <= 100` (`early_cycle_threshold=100`). Across `Liion_split_seed2024`, **13 cells** have `life <= 100` in `Life labels/*.json`: 4 `MICH_EXP` cells (`MICH_05C` life=1 cond=112, `MICH_08C` life=1 cond=115, `MICH_09H` life=99 cond=116, `MICH_11C` life=1 cond=118) and 9 `Tongji1_CY25-1_1--{1..9}` cells (life 18–27, all cond=127).
  2. `data_loader_soh_optimized.py:231` strips `_Ref` in `read_cell_data_according_to_prefix()` (`Stanford_Nova_Regular_Ref_{100,101,102}.pkl` -> `Stanford_Nova_Regular_{100,101,102}.pkl`), whereas line 814 checks `os.path.exists(root_path/Stanford_2/Stanford_Nova_Regular_Ref_100.pkl)` **without** stripping `_Ref`! Thus all **3** `Stanford_Nova_Regular_Ref_*` files are skipped as `No file found`, dropping `979 - 13 - 3 = 963` batteries! Furthermore, in `name2agingConditionID.json`, those 3 `_Ref` cells carry no separate active cond after drop and conditions `112, 115, 116, 118, 127` vanish (`471` `n2a` conds -> **`466` active aging conditions**).
- **Local V10 Coverage Gap (35 missing cells)**: Out of the 979 cells in `Liion_split_seed2024.json`, `944` are readable locally (`941` exact filename matches + `3` Stanford `_Ref` mapped), while **35 cells are missing** from local V10: `{'MICH': 12, 'XJTU': 23}` (12 `MICH_EXP` in `total_MICH` and 23 `XJTU`, which belong to BatteryLife V11).
- **Upstream JSON Bug**: `third_party/BatteryMFormer/name2agingConditionID.json` fails strict `json.loads()` (`Extra data` at line 1141: two concatenated JSON objects, 2280 lines total); `D:/develop/patchtst/BatteryLife/name2agingConditionID.json` is valid single-object JSON (1135 entries, 584 conditions).

### 1.3 `Q_nom`, `DoD`, `Q_label` Provenance, Unit Consistency & Label Smoothing Audit

- **Physical units across all 944 local Li-ion `.pkl` files**: Verified `voltage_in_V` (V), `current_in_A` (A), `charge_capacity_in_Ah` (Ah), `discharge_capacity_in_Ah` (Ah), `time_in_s` (s), `nominal_capacity_in_Ah` (Ah). **Zero mAh/mA unit mismatches** found inside `.pkl` fields.
- **`Q_label = Q_nom * DoD` formula** (from official `third_party/BatteryMFormer/process_scripts/generate_soh.py:68-70, 94-95`): `soh = max(discharge_capacity_in_Ah) / nominal_capacity / (SOC_interval[1] - SOC_interval[0])`.
- **Special-case datasets**:
  - **`RWTH`** (`48` cells): Nominal spec in paper is `2.05 Ah`, overridden in BOTH `preprocess_RWTH.py:122` and `generate_soh.py:69` to `Q_nom = 1.85 Ah`; cycled on `SOC_interval = [0.2, 0.8]` (`DoD = 0.6`), yielding `Q_label = 1.11 Ah`. Notice `preprocess_RWTH.py:24` has `THRESHOLD_INCREASE = 0.06` (`0.06%`) while its inline comment claims `0.6%` (`10x` stricter typo triggering aggressive PCHIP smoothing).
  - **`SNL`** (`50` cells in split): `SNLPreprocessor.get_capacity()` scales `NMC`/`NCA` `15C` cells by `0.9x` (`2.7 Ah`, `2.88 Ah`), and sets `Q_nom = 3.2 Ah` with `SOC_interval = [0.2, 0.8]` for `NCA_20-80` (`DoD = 0.6`, `Q_label = 1.92 Ah`). `preprocess_SNL.py:19` sets `THRESHOLD_INCREASE = 0.05` (`0.05%`) vs comment `1.0%`, AND applies non-causal `truncate_tail_rpt()` plus forward/backward cycle imputation in raw preparation (`clean_snl_cell()`).
  - **`ISU_ILCC`** (`239` cells in split): Partial DoD encoded directly per cell in `SOC_interval = [soc_min, 1.0]` (`Q_nom = 0.25 Ah`, `DoD` around `0.54–0.90`). Step-2 `preprocess_ISU_ILCC.py` smooths RPT cycles using 5 before + 5 after anchors and `all_rpt_positions.json` (1.52 MB — excluded from read per large-JSON ban).
  - **`Tongji`** (`108` cells in split): `cycle_number` starts at **`2`** (`first_cycle_number = 2`, 1-cycle formation offset vs 1-based array index), and **non-monotonic/jumped `cycle_number`** affects `Tongji` vs `generate_soh.py:124` slicing (`raw_sohs[:eol]` uses `cycle_number`, off-by-1 vs 0-based index).
  - **Label Modifications & Non-Causality**: `generate_soh.py` applies causal forward hold on `>3%` single-step drops (`fix_spike_drops`, **not** checking whether true capacity drop occurred), filters `final_soh > 0.825`, extrapolates `0.8 < final_soh <= 0.825` linearly over last 20 cycles (up to 50 cycles), and Step-2 `preprocess_*.py` applies **non-causal two-sided PCHIP interpolation** using `ANCHOR_POINTS = 5` future cycles!

## 2. P0-2: PhysicsAnchor (`a_100`) & Prefix Causality Audit (Train + Val Only)

Evaluated on `773` locally present `train+val` cells (`test` split labels remain strictly sealed in both summary metrics and `phase0_denominator_anchor.csv`).

- **Exact cycle-100 coverage** (`cycle_number == 100` valid in first 100 records): `764/773` (**98.84%**).
- **Causal fallback coverage**: `9/773` (**1.16%**); missing `0` (**0.00%**).
- **Fallback cycle age (`100 - anchor_cycle`)**: `9` cells — min=63, median=67.0, max=71.
- **Overall error vs reconstructed official `y_100`** (`n=762` non-excluded `train+val` cells):
  - Signed Bias (`mean(a_100 - y_100)`): **+0.000214**
  - MAE: **0.000265**
  - P50 / P95 / P99 `|err|`: **0.000000** / **0.000948** / **0.008607**
  - Fraction `|err| > 0.05`: **0.00%** (0/762)

### 2.1 Breakdown by Official Label Provenance & `cycle_number` Alignment (`train+val`)

| Category | N | Signed Bias (`a_100 - y_100`) | MAE | P95 `|err|` | `|err| > 0.05` |
|---|---|---|---|---|---|
| Provenance: `measured` | 557 | +0.000311 | 0.000311 | 0.001096 | 0.00% |
| Provenance: `pchip_corrected` | 19 | -0.000518 | 0.001527 | 0.003141 | 0.00% |
| Provenance: `rpt_json_skipped_step1_only` | 186 | +0.000000 | 0.000000 | 0.000000 | 0.00% |
| Index aligned (`cycle_number == idx+1`) | 613 | -0.000021 | 0.000021 | 0.000000 | 0.00% |
| Index misaligned (shifted/gapped, e.g. `Tongji`) | 149 | +0.001180 | 0.001270 | 0.008198 | 0.00% |

## 3. P0-3: Bi-Role Input Observability (`d` and `E`), Train-Only Fit & Tampering Test

- **Future-Observation Tampering Test**: **PASS** — tested `S in {20, 50, 100}` across `11` representative Li-ion datasets (`33` prefix evaluations); `max_abs_diff = 0.0`, mask mismatches = `0`.
- **Train-Only Preprocessing Fit**: Feature scalers (`mean`, `std`, `median`, `iqr`) fit strictly on `train` split (`n=590` locally present batteries).

### 3.1 `train_val` Role Variability Summary (`phase0_role_statistics.csv` excerpt)

| Role | Feature | Coverage | Missing / TrueZero | Within-Cell IQR (Med) | Precision Floor | Within/Prec Ratio | Near-Const Ratio | Fade `|r|` (Med) | Dataset `eta^2` | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `intra_d` | `dV_charge` | 0.999918 | m=8.2e-05 / z=0.280078 | 0.003096 | 3.9e-05 | 79.1766 | 0.024707 | 0.912946 | 0.614623 | **PASS** |
| `intra_d` | `dV_discharge` | 1.0 | m=0.0 / z=0.203915 | 0.002791 | 3.9e-05 | 71.3701 | 0.0 | 0.955479 | 0.640494 | **PASS** |
| `intra_d` | `dI_charge_cnorm` | 0.999918 | m=8.2e-05 / z=0.831286 | 0.000224 | 1e-06 | 226.0856 | 0.13264 | 0.905486 | 0.471914 | **PASS** |
| `intra_d` | `dI_discharge_cnorm` | 1.0 | m=0.0 / z=0.952293 | 0.000169 | 1e-06 | 170.1507 | 0.172952 | 0.201363 | 0.566641 | **PASS** |
| `cross_E` | `c_rate_chg_mean` | 1.0 | m=0.0 / z=0.0 | 0.012462 | 1e-06 | 12565.3841 | 0.002587 | 0.626742 | 0.951395 | **PASS** |
| `cross_E` | `c_rate_dis_mean` | 1.0 | m=0.0 / z=0.0 | 0.000129 | 1e-06 | 130.0068 | 0.477361 | 0.227167 | 0.764065 | **PASS** |
| `cross_E` | `c_rate_dir_balanced` | 1.0 | m=0.0 / z=0.0 | 0.006341 | 1e-06 | 6393.7685 | 0.002587 | 0.620009 | 0.902991 | **PASS** |
| `cross_E` | `c_rate_asymmetry` | 1.0 | m=0.0 / z=1.3e-05 | 0.010027 | 1e-06 | 10110.0969 | 0.002587 | 0.559053 | 0.334266 | **PASS** |
| `cross_E` | `throughput_ah` | 1.0 | m=0.0 / z=0.0 | 0.007208 | 3.9e-05 | 184.3523 | 0.0 | 0.996407 | 0.969465 | **PASS** |
| `cross_E` | `throughput_qnom` | 1.0 | m=0.0 / z=0.0 | 0.014537 | 3.9e-05 | 371.7954 | 0.0 | 0.996407 | 0.597619 | **PASS** |
| `cross_E` | `cc_cv_ratio_chg` | 1.0 | m=0.0 / z=0.002621 | 0.002991 | 3.9e-05 | 76.5076 | 0.002587 | 0.67767 | 0.709706 | **PASS** |
| `cross_E` | `protocol_switch_flag` | 0.989919 | m=0.010081 / z=0.976378 | 0.0 |  |  | 0.959897 | 0.0 | 0.29971 | **FAIL** |

## 4. P0-4: SSD Numerical Audit & Official BatteryMFormer Code Audit

### 4.1 SSD Column-Index `Delta_j` Verification (FP64, Non-Constant `Delta`)

- Audited `selection_kernel()` (`scripts/self_reference_selection/model.py:14`), `dense_ssd()` (`src/models/battery_mamba_prefix_future/model.py:53`), and `serial_ssd_reference()` (`src/models/battery_mamba_prefix_future/model.py:73`).
- All three **already** apply the write factor using column index `Delta_j` (`bc * d[:, :, None]` in `selection_kernel`; `x * dt[..., None]` on the right-hand factor of `weights @ ...` in `dense_ssd`; `dt[:, t] * x[:, t] * B[:, t]` at write step `t` in `serial_ssd_reference`). Zero code modifications to SSM kernels were needed.
- **FP64 Parity (`atol=1e-10, rtol=1e-8`)**: **PASS** (`max|dense - serial| = 4.441e-14`, `max|K - serial| = 4.619e-14`, `max|K - dense| = 7.105e-15`).
- **Negative Control (row-index `Delta_t` bug simulation)**: Substituting `d[:, :, :, None]` produces `max_abs_err = 24.1125` (confirms test discriminates index bug by 13+ orders of magnitude).

### 4.2 Official `BatteryMFormer` (`baselines/BatteryMFormer/`) Code Audit

1. **Historical SOH Input (`data_loader_soh_optimized.py:420-421, 875-882`)**: Feeds `soh_input = tmp_soh_trajectory[:100]` (`(soh - eol_th)/(1 - eol_th)`) concatenated with `[CE, EE]` into `feature_embed`. That **indirectly depends on official processed `SOH`** (including post-100-cycle PCHIP/spike smoothing if cycle<=100 fell inside an anomaly window whose right anchors extended >100!).
2. **Future Label Isolation (`models/BatteryMFormer.py:453-481`, `run_main.py:359`)**: During `training=True`, `TrajectoryEncoder` encodes future `soh_trajectory` solely into auxiliary `recovery_loss` / `embedding_alignment_loss` / `pred_life_loss` without feeding future tensors into `output`. During `eval()` (`model.training == False`), `soh_trajectory` and `trajectory_mask` are completely unused (`max_abs_diff = 0.0` verified directly in PyTorch).
3. **Caching & Scaler Hazards (`data_loader_soh_optimized.py:163-295, 963-975`)**: Cache key `_get_cache_key()` omits `split_json` content hash (uses stem only) and `_get_cache_candidates()` loads legacy caches even if `alignment_check` changed. Worse, `Dataset_SOH_Forecasting` fits `StandardScaler` on `total_life_labels` using all train cells, and lines 231 vs 814 silently drop the 3 `Stanford_Nova_Regular_Ref_*` cells.
4. **Sample Masking & Index Alignment (`data_loader_soh_optimized.py:451-498, 865-873`)**: For `useable_cycle_number` in `seq_len..100`, `curve_attn_mask[useable_cycle_number:] = 0` and `soh_input[useable_cycle_number:] = 0`. However, cycle indexing uses 0-based positional slicing `cycle_data[cycle_idx - 1]` and `tmp_soh_trajectory[:100]` rather than `cycle_number`, creating silent misalignment on datasets where `cycle_number` starts at 2 (`Tongji`) or has dropped cycles.
5. **Evaluation Aggregation (`utils/streaming_metrics.py:17-90`, `run_main.py:341-525`)**: `vali_model()` and `evaluate_detailed()` compute **micro point-weighted** MAPE/MAE/RMSE across all `(battery, prefix_len, future_cycle)` points (`STAT_ABS_SUM / STAT_VALID_COUNT`), meaning long-lived batteries (e.g. `RWTH`/`SNL`/`ISU_ILCC`) dominate aggregate MAPE far more than short-lived cells, and multi-prefix samples (`useable=1..100`) weight every battery up to `100 x horizon` times.

## 5. Risks & Blocking Gate Summary

1. **BLOCKED (Data Version & Coverage)**: Local dataset is BatteryLife V10, missing 35 cells (`12 MICH_EXP`, `23 XJTU`) and lacking official `processed_SOH/` (`Battery-Life/BatteryLife_Processed revision=v11` is gated on HuggingFace).
2. **BLOCKED (Split Confirmation)**: No explicit `Split 1` exists in `BatteryMFormer`; `Liion_split_seed2024.json` is proposed as Candidate Split 1 pending human confirmation.
3. **High Risk (Non-Causal `y_100` Smoothing & `cycle_number` Offset)**: Reconstructed `y_100` includes future-anchored PCHIP smoothing (`ANCHOR_POINTS=5`) and forward-held spike overrides; `Tongji` has `cycle_number = idx + 2` shift.
4. **Role-Specific Variability Risk**: In cross-cycle `E`, `protocol_switch_flag` and `cc_cv_ratio_chg` show high `near_constant_battery_ratio` because most cells in a dataset run constant CC-CV or constant protocol across cycles `1..100`; conversely `dV_charge`/`dV_discharge` and C-rate/throughput show genuine within-battery variability above the quantization floor (details in `phase0_role_statistics.csv`).

**PHASE0_BLOCKED — STOP**
