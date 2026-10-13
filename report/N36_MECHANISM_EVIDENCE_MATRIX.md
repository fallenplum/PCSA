# N36机制证据矩阵

| hypothesis | probe_gate | forecast_screen | controls_complete | final_GO_NO_GO |
|---|---|---|---|---|
| H1 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | FAIL | False | NO_GO_NOT_PROMOTED |
| H2 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | SKIPPED_BY_P1_GATE | False | NO_GO_NOT_PROMOTED |
| H3 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | FAIL | False | NO_GO_NOT_PROMOTED |
| H4 | CONDITIONAL_ON_H3 | NOT_OPEN_NO_COMPLEMENTARITY | False | NO_GO_NOT_OPEN |

| candidate | control | pairs | mean_gain_pp | positive_domains | worst_gain_pp | domain_bootstrap_ci_low_pp | domain_bootstrap_ci_high_pp |
|---|---|---|---|---|---|---|---|
| A1 | A0 | 4 | 0.255593 | 2 | -0.960073 | -0.679533 | 1.396092 |
| A2 | A0 | 4 | 0.477120 | 3 | -0.782345 | -0.533082 | 1.838638 |
| A4 | A0 | 4 | 0.230972 | 3 | -0.590710 | -0.366243 | 0.846783 |
| A5 | A0 | 4 | 0.237886 | 3 | -0.420517 | -0.281933 | 0.886494 |
| A11 | A0 | 4 | 0.226170 | 2 | -0.698829 | -0.479472 | 1.072486 |
| A2 | A1 | 4 | 0.221527 | 4 | 0.052617 | 0.075583 | 0.442546 |
| A4 | A1 | 4 | -0.024621 | 3 | -0.792158 | -0.549309 | 0.313290 |
| A4 | A5 | 4 | -0.006914 | 2 | -0.170194 | -0.119342 | 0.114002 |
| A4 | A11 | 4 | 0.004802 | 2 | -0.342669 | -0.229972 | 0.220822 |
| A4 | A2 | 4 | -0.246148 | 3 | -1.349370 | -0.988914 | 0.163898 |
