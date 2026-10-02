# N1A Input Semantics

The N1A attribution matrix uses the canonical fold corpus consumed by N1-C0.

## Physical inputs

`physical = concat([soh_input[..., None], cycle_features], axis=-1)` has shape `[B, 100, 3]`:

| Index | Field | Meaning | Normalization |
|---:|---|---|---|
| 0 | `soh_input` | observed SOH prefix through cycle 100 | source-train mean/std, fold-local |
| 1 | `cycle_features[..., 0]` | coulombic efficiency (CE) | source-train mean/std, fold-local |
| 2 | `cycle_features[..., 1]` | energy efficiency (EE) | source-train mean/std, fold-local |

The CE/EE interpretation is confirmed by the repository's observable-state audit (`scripts/audit_observable_degradation_state_v1.py`) and the N0 task contract. N1A does not infer these names from feature magnitudes.

## Curve inputs

The canonical curve tensor has shape `[B, 100, 4, 300]` and order:

| Index | Channel | Meaning |
|---:|---|---|
| 0 | voltage | source curve channel |
| 1 | current | source curve channel |
| 2 | capacity | source curve channel |
| 3 | normalized coordinate | deterministic within-cycle coordinate in `[0, 1]` |

The coordinate is present in every N1A variant. It is deterministic across batteries, with the corpus audit showing the same monotone 300-point grid from 0 to 1. RAW denotes channels 0–2; COORD denotes channel 3.

## Missing values and masks

The four development fold corpora have finite values for curves, SOH, cycle features, and targets. Each has 100 visible input cycles. `cycle_attn_mask` is passed to the C0 history encoder; `trajectory_mask` is used only for the masked trajectory loss and source-validation metrics.

## Ablation rule

All inputs are standardized using source-train statistics before masking. A removed standardized modality is set to zero, which is mean imputation in normalized space. Tensor dimensions remain `[B, 100, 4, 300]` and `[B, 100, 3]` in all variants.
