# N2R Git Provenance

| Item | Value |
|---|---|
| Parent branch | `codex/n2-electrochemical-morphology-encoder` |
| Parent remote | `fallenplum/PCSA` |
| Parent SHA | `df6677a91660c9823d51cfa1bde1e791f8a4f500` |
| Experiment branch | `codex/n2r-globalconv-deformation-fusion` |
| Implementation base SHA | `423e308aaa97f5bbc8ed2cc848adbebc75a6c291` |
| N2R lock | `configs/N2R_ARCHITECTURE_LOCK.json` |
| Seed | `2024` |
| Development folds | `HUST, ISU_ILCC, RWTH, MATR` |
| Outer-test access | `false` |
| Working tree | Existing unrelated changes retained; N2R artifacts are isolated in N2R paths |

N2R reuses the N1A/N2 global Conv1D morphology extractor, the four-layer history Transformer, direct decoder, source-train-only normalization, source split, evaluator, optimizer, and trajectory loss. Only per-cycle global morphology fusion changes.
