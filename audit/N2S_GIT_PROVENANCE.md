# N2S Git Provenance

| Item | Value |
|---|---|
| Parent branch | `codex/n2r-globalconv-deformation-fusion` |
| Parent SHA | `d7b83cf498914efb8bebbc31d0bccbdb08cfbd45` |
| Parent remote branch | `fallenplum/PCSA:codex/n2r-globalconv-deformation-fusion` |
| Parent remote SHA | `f6f86d4cc7f8166b53fb3b891254ad05c0ae8616` |
| Experiment branch | `codex/n2s-baseline-preserving-deformation-adapter` |
| Local implementation commit | `02a0271` (`Add N2S baseline-preserving residual screen`) |
| Local final branch SHA | `a6cb8b86cdaaf638fb4e77de34bb39b8ed24852c` |
| Remote delivery commits | `04d74b70ed8d7de3a5b5adcb92871c7b3b247bd2` plus byte-safe correction `b26b6cf4715ca4756e47e0655909578fb7a7afd5` and provenance `1e55ba179ebe740ff297e8ca7465502cee483692` |
| N2S lock | `configs/N2S_ARCHITECTURE_LOCK.json` |
| N2S lock SHA-256 | `1C1DDB4E6F1984DCBB725A544C3D78AD1F44FFFEDAF1DC52CDE3F264A05E0C0A` |
| N1 candidate config SHA-256 | `9645DA68E46D802574000C51975D7EEFA27A8BF3123D3DE22EBBE693DB458247` |
| Seed | `2024` |
| Development folds | `HUST, ISU_ILCC, RWTH, MATR` |
| Outer-test access | `false` |
| Working tree | N2S artifacts isolated in this branch; historical N1/N1A/N2/N2R paths are not rewritten |

N2S reuses the N1A-V4/N2-C0 exact cycle encoder in `src/models/n1_history_query.py` and the N1A runner in `scripts/run_n1a_input_attribution.py`, including the history Transformer, direct decoder, source-train-only normalization, evaluator, optimizer, and trajectory loss. The new side branch shares the original Conv1D object and is zero initialized at the final residual layer.

The N2S tree was created from the remote N2R tree and checked by API readback. The main checkout was not staged or rewritten; generated data and ignored checkpoints remain outside the pushed artifact set.
