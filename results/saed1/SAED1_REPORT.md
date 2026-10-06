# SAED1 phenotype/evolution decomposition screen

- Protocol: seed2024, 4 development folds, 4 cells, 16 corrected fits.
- Base input contract: exact N1A-V4_SOH_RAW (`[SOH,0,0]` physical stream after shared standardization).
- The earlier CE/EE-input batch is invalidated and excluded; see `audit/SAED1_REPAIR_HISTORY.json`.
- `horizon_effects.csv` uses decoded real SOH (`0.2 * encoded + 0.8`); see `audit/SAED1_HORIZON_AUDIT.json`.

## Corrected screen

| Cell | mean dataset-macro MAPE (%) |
|---|---:|
| A0_ANCHOR_BASE | 1.757861 |
| P0_RAW_AUX_CONTROL | 1.690812 |
| P1_GLOBAL_CENTERED_CONTROL | 1.749876 |
| P2_SELF_RELATIVE_CONTROL | 1.709874 |
| P3_PHENOTYPE_EVOLUTION | 1.728917 |

P3 vs A0 gain: **0.028944 pp**; P3 vs strongest control (P0_RAW_AUX_CONTROL) gain: **-0.038104 pp**.

## Decision

The pre-registered seed-2024 screen is **FAIL**. No seed-42/3407 confirmation fits were run. Outer LODO test batteries were not accessed.
