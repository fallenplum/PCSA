# A1 P1A Primary Matched Mechanism Screening

- status: **MECHANISM_UNSUPPORTED**
- seed: `2024`
- test split: **sealed / not evaluated**

## Fold metrics

| Fold | DIRECT-ABS MAPE (%) | STATE-DYN-REC MAPE (%) | DIRECT - STATE (pp) |
|---|---:|---:|---:|
| HUST | 3.058192 | 4.105673 | -1.047481 |
| ISU_ILCC | 2.749748 | 3.468408 | -0.718660 |
| RWTH | 3.297190 | 4.098801 | -0.801612 |
| MATR | 3.195247 | 4.030651 | -0.835404 |
| **Macro** | **3.075094** | **3.925883** | **-0.850789** |

## Gate decision

- Gate A (STATE-DYN-REC beats DIRECT-ABS by >=0.08 pp and improves >=3/4 folds): **FAIL**
- Gate B (within +0.15 pp of B0=1.608389%): **FAIL**
- Gate C (no fold regression >0.20 pp): **FAIL**

## Decision

P1A failed its pre-registered gates. Per the prompt, P1B attribution and P2 six-configuration confirmation are not run, and the A1 physics-state mainline is stopped. The result is a negative mechanism finding, not a missing checkpoint.

## Diagnostics

The required P1A diagnostics are in `all_per_battery_metrics.csv` and figures 01-07. The learned state remains soft-assimilated; no observed q_K was copied into the future initial state.
