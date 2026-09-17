# FEATURE LINEAGE GUARD

| Seed | Fold | LoRA train | Test | Test ∩ LoRA train | Random traces | Status |
|---:|---:|---:|---:|---:|---:|---|
| 2024 | 0 | 429 | 44 | 0 | 10 | **PASS** |
| 2024 | 1 | 372 | 103 | 0 | 10 | **PASS** |
| 2024 | 2 | 431 | 101 | 0 | 10 | **PASS** |

Each sampled path is recorded as feature archive → fold-specific LoRA checkpoint → exact LoRA-train battery IDs.
