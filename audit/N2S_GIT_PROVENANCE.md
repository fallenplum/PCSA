# N2S Git Provenance

| Item | Value |
|---|---|
| Parent branch | `codex/n2r-globalconv-deformation-fusion` |
| Parent SHA | `d7b83cf498914efb8bebbc31d0bccbdb08cfbd45` |
| Parent remote branch | `fallenplum/PCSA:codex/n2r-globalconv-deformation-fusion` |
| Experiment branch | `codex/n2s-baseline-preserving-deformation-adapter` |
| N2S lock | `configs/N2S_ARCHITECTURE_LOCK.json` |
| Seed | `2024` |
| Development folds | `HUST, ISU_ILCC, RWTH, MATR` |
| Outer-test access | `false` |
| Working tree | N2S artifacts isolated in this branch; historical N1/N1A/N2/N2R paths are not rewritten |

N2S reuses the N1A-V4/N2-C0 exact cycle encoder, history Transformer, direct decoder, source-train-only normalization, evaluator, optimizer, and trajectory loss. The new side branch shares the original Conv1D object and is zero initialized at the final residual layer.
