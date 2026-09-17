# Final Residual Lineage Audit

本文件只记录本轮实时哈希和集合审计；旧报告不作为通过依据。

- 已验证可复用 cell：9/9
- 允许补跑的缺失 cell：0/9

| seed | fold | outer family | source | status |
|---:|---:|---|---|---|
| 42 | 0 | HUST | `experiments/tsfm_paperlock_v1/relative_pcsa_selected_multiseed_v1` | REUSABLE_VERIFIED |
| 42 | 1 | MATR | `experiments/tsfm_paperlock_v1/final_candidate_clean_paperlock_v1` | REUSABLE_VERIFIED |
| 42 | 2 | Stanford | `experiments/tsfm_paperlock_v1/relative_pcsa_selected_multiseed_v1` | REUSABLE_VERIFIED |
| 2024 | 0 | HUST | `experiments/tsfm_paperlock_v1/pcsa_leakage_safe_mechanism_v1` | REUSABLE_VERIFIED |
| 2024 | 1 | MATR | `experiments/tsfm_paperlock_v1/pcsa_leakage_safe_mechanism_v1` | REUSABLE_VERIFIED |
| 2024 | 2 | Stanford | `experiments/tsfm_paperlock_v1/pcsa_leakage_safe_mechanism_v1` | REUSABLE_VERIFIED |
| 3407 | 0 | HUST | `experiments/tsfm_paperlock_v1/relative_pcsa_selected_multiseed_v1` | REUSABLE_VERIFIED |
| 3407 | 1 | MATR | `experiments/tsfm_paperlock_v1/final_candidate_clean_paperlock_v1` | REUSABLE_VERIFIED |
| 3407 | 2 | Stanford | `experiments/tsfm_paperlock_v1/relative_pcsa_selected_multiseed_v1` | REUSABLE_VERIFIED |

## Lineage gate

仅当 9 个 cell 均通过同一套实时审计后，才签发 `FINAL-RESIDUAL-LINEAGE-VERIFIED`。
