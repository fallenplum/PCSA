# RDE B1 matched development report

- status: **UNSUPPORTED**
- protocol: four exact LODO folds (`HUST`, `ISU_ILCC`, `RWTH`, `MATR`), seed `2024`
- outer test: **sealed and not evaluated**

## Matched validation result

| Fold | B0 K=100 val MAPE (%) | B1 K=100 val MAPE (%) | B0−B1 (pp) |
|---|---:|---:|---:|
| HUST | 1.721873 | 1.803288 | -0.081414 |
| ISU_ILCC | 1.466684 | 1.489156 | -0.022472 |
| RWTH | 2.014821 | 2.170964 | -0.156143 |
| MATR | 1.786529 | 1.996633 | -0.210104 |

- macro delta: **-0.117533 pp**
- positive folds: **0/4**
- hard-transfer mean (`HUST`, `ISU_ILCC`): **-0.051943 pp**
- easy-fold mean (`RWTH`, `MATR`): **-0.183123 pp**
- B0 wall time: **22.09 min**
- B1 wall time: **31.93 min**
- mean seconds/epoch: **B0 10.865; B1 15.085**
- mean minutes/fit: **B0 5.52; B1 7.98**
- P1 wall time: **54.58 min**
- P2 wall time: **N/A (P1 gate failed)**
- peak VRAM: **not captured by the P1 runner**
- B1 trainable parameters: **[592768]**

## Decision checks

- FAIL: `macro_delta_at_least_0_10_pp`
- FAIL: `positive_folds_at_least_3_of_4`
- FAIL: `hard_delta_at_least_0_10_pp`
- FAIL: `no_easy_fold_regresses_over_0_20_pp`

## RDE diagnostics (validation batches, fold mean)

- `dynamics_norm`: `2.78177985`
- `dynamics_to_state_norm_ratio`: `3048.93708541`
- `gate_std`: `0.13072134`
- `mean_alpha_s1`: `0.43000094`
- `mean_alpha_s20`: `0.33284616`
- `mean_alpha_s5`: `0.38224935`
- `mean_gate`: `0.50142138`
- `state_norm`: `8.87315096`

## Interpretation

B1 is evaluated as a single representation change. The SOH anchor and downstream decoder are inherited from B0.
The P1 gate is deliberately fixed before any outer-test access; a failed gate stops the experiment and forbids scale tuning or module additions.

### 优势

- Prefix normalization and relative dynamics are defined from visible tokens only, so the mechanism has a direct leakage audit.
- The added encoder remains below the 0.75M trainable-parameter budget.

### 劣势（风险）

- Relative dynamics can remove absolute latent information that is useful for some datasets.
- A four-fold, one-seed screen is a gate, not formal evidence; formal evaluation is allowed only when every fixed threshold passes.
