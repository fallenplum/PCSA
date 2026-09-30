# RDE B1 development outputs

This directory records the prompt-gated B1 matched development screen:

- four exact LODO folds: `HUST`, `ISU_ILCC`, `RWTH`, `MATR`;
- `seed=2024`, `K=100`, validation-only checkpoint selection;
- outer test remained sealed and was not evaluated;
- the finalized status is `UNSUPPORTED` because the fixed P1 gates failed.

The tracked files are compact JSON/CSV metadata, summaries, diagnostics, run
manifests, fingerprints, and the aggregate status files. The local
`best_model.pt` checkpoints and `cell.log` files are intentionally excluded
from Git because they are generated binary/log artifacts; the source scripts
can reproduce them when the external feature cache is available.
