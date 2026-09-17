# Chemistry Exposure Audit

## Scope

This experiment is a new, source-only training branch. Its final checkpoints are
created below `cross_chemistry_zero_shot_v1/li_only_source/seed*/`; no existing
family-exclusive checkpoint is eligible as final zero-shot evidence.

## Battery-specific stages

| Stage | Permitted data | Na-ion / Zn-ion access |
|---|---|---|
| Battery LoRA | Li-ion source train (429 cells) | Prohibited |
| Moirai feature normalization | Li-ion source train curve channels | Prohibited |
| PCSA fitting and selection | Li-ion source train/validation | Prohibited |
| Residual adapter fitting and checkpoint lock | Li-ion source train/validation | Prohibited |
| Hyperparameter selection | Locked before target inference, using Li-ion validation only | Prohibited |
| Target feature extraction | Target inputs only, using source normalization manifest | Labels prohibited |
| Target evaluation | Sealed target labels after prediction | Permitted only for metrics |

The source corpus is `experiments/hdhformer_v3_family_exclusive/folds/fold0/corpus.npz`
(SHA256 `8cabf7f0986230b17e1d2af8ab843990f24b4a147a4271e4c26b4e2ddef794c5`).
Its training families are CALCE, ISU-ILCC, MICH, RWTH, SNL, Stanford, Tongji1,
Tongji2, Tongji3, and UL-PUR; MATR is validation-only. HUST is not accessed.

## Generic foundation exposure

Moirai's public generic pretraining provenance is external to this repository.
Whether that corpus includes Na-ion or Zn-ion battery data is **unknown and not
controlled**. Therefore this audit supports only the stricter, reproducible
claim that all project-specific battery continuation and task adaptation are
Li-ion-only; it does not claim chemistry exclusion from generic foundation
pretraining.

## Status

Battery-specific exposure status: **Li-only by protocol**. All three seed source
manifests, target manifests, checkpoints, and sealed evaluation hashes are now
present; the exposure audit is complete. Generic Moirai pretraining provenance
remains external and uncontrolled as stated above.
