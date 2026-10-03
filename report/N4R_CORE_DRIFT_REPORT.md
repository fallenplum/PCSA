# N4R Core Drift Report

Mean normalized drift across folds:

| Module | C1 | C3 |
|---|---:|---:|
| cycle encoder | 0.037009 | 0.037683 |
| position | 1.018951 | 1.045692 |
| Transformer | 0.043119 | 0.043925 |
| history norm | 0.003414 | 0.003458 |
| direct head | 0.056470 | 0.057374 |

The position ratio is inflated by the small scale of its zero-initialized parameter and is descriptive only.
