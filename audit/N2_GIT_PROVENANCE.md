# N2 Git Provenance

| Item | Value |
|---|---|
| Parent branch | `codex/n1a-c0-input-attribution` |
| Parent remote | `fallenplum/PCSA` |
| Experiment branch | `codex/n2-electrochemical-morphology-encoder` |
| Parent commit | `edcd3a6ed590d5e64a7cbb605759750b1a1cf0da` |
| N1A lock | `configs/N1A_INPUT_ATTRIBUTION_LOCK.json` |
| N2 lock | `configs/N2_ARCHITECTURE_SCREEN_LOCK.json` |
| Seed | `2024` |
| Development folds | `HUST, ISU_ILCC, RWTH, MATR` |
| Outer-test access | `false` |
| Pre-existing worktree changes | Retained; N2 files are isolated in the result tree and unrelated changes are untouched |

N2 replaces only the per-cycle curve encoder. The history Transformer, direct trajectory decoder, source-train-only normalization, source split, evaluator, and loss remain inherited from N1A-V4.
