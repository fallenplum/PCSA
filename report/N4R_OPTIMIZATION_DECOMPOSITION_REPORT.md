# N4R Optimization Decomposition Report

Track A loads the same validation-selected H0 checkpoint in every cell. C1/C2/C3 use a newly initialized AdamW state, so they are second-stage restart fine-tuning, not exact continuation.

| Contrast | Mean gain (pp) | Positive folds |
|---|---:|---:|
| C0 to C1 | 0.142197 | 4/4 |
| C0 to C2 | 0.043422 | 3/4 |
| C0 to C3 | 0.141784 | 4/4 |
| C1 to C3 | -0.000413 | 2/4 |
| C2 to C3 | 0.098362 | 4/4 |

The old gain is explained almost entirely by the second optimization stage. Adapter marginal value beyond matched full-model restart is not reliable.
