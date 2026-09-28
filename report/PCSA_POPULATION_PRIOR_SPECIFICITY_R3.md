# PCSA Population Prior Specificity R3

Status: P1 complete; Gate A and Gate B fail. The 30-cell P1 matrix completed with 0 failures. Outer-test labels remain sealed. Scope: CALCE/MICH development validation, K=100.

Effect is control MAPE minus ADM MAPE; positive values favor ADM.

| Comparison | Mean effect (pp) | SD (pp) | CALCE mean | MICH mean | Positive cells |
|---|---:|---:|---:|---:|---:|
| ZERO - ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL - ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM - ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN - ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

Gate A requires ZERO - ADM > +0.03 pp and at least 5/6 positive cells; it fails. Gate B requires a qualifying GLOBAL or PERM comparison; both fail.

Classification: HYPOTHESIS_ONLY. P2 Prior x Anchor factorial and later phases are stopped by the protocol. No architecture lock or outer-test claim is produced.
