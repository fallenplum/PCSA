# TH1 Cross-Backbone State-Anchor Generality

## 1. Research question

Does the state-anchored target coordinate improve forecasting across backbone families under a matched source-only protocol?

Completed artifacts: 168/168 compatible-run slots. Final incremental-panel decision: **TH1_MODERATE_GENERALITY**.

## 2. Compatibility and provenance

The requested extension contains 8 candidates. Completed compatible backbones are MLP, GRU, Transformer, CPTransformer, BatteryMFormer, ConvTimeNet, DLinear. Mamba2 remains in the compatibility ledger and is not numerically aggregated when the host cannot invoke the pre-existing WSL2 environment; no fallback is used. No outer-test labels were accessed and no checkpoint artifacts were retained.

## 3. Controlled common-input / native panel

GRU uses the shared CycleEncoder token contract. CPTransformer uses CPTransformer-FM with observed SOH/CE/EE in both cells. ConvTimeNet and DLinear use their native current_voltage contract with a locked 128-query output, and BatteryMFormer uses its native curve plus physical-feature contract.

## 4. Per-backbone paired effects

| Backbone | ABS dataset-macro MAPE (%) | ANCHOR (%) | Gain (pp) | Relative gain (%) | Positive pair fraction |
|---|---:|---:|---:|---:|---:|
| MLP | 1.9393 | 1.7239 | 0.2154 | 11.107 | 1.000 |
| GRU | 1.9062 | 1.7196 | 0.1866 | 9.791 | 1.000 |
| Transformer | 1.8124 | 1.7464 | 0.0660 | 3.640 | 0.750 |
| CPTransformer | 2.4296 | 2.1655 | 0.2641 | 10.871 | 0.917 |
| BatteryMFormer | 1.9620 | 1.7887 | 0.1733 | 8.835 | 1.000 |
| ConvTimeNet | 10.7440 | 8.0239 | 2.7201 | 25.318 | 1.000 |
| DLinear | 3.1064 | 2.1815 | 0.9248 | 29.772 | 1.000 |

## 5. Multi-seed / multi-fold consistency

Seed and fold summaries are in the corresponding CSV artifacts; no negative cells were hidden.

## 6. Hierarchical bootstrap

Bootstrap seed is 20261004; each replicate samples source-validation datasets uniformly and batteries with replacement within dataset.

| Backbone | Mean gain (pp) | 95% interval (pp) | P(gain>0) |
|---|---:|---:|---:|
| MLP | 0.2161 | [0.1291, 0.3144] | 1.0000 |
| GRU | 0.1865 | [0.1075, 0.2720] | 1.0000 |
| Transformer | 0.0663 | [-0.0247, 0.1490] | 0.9278 |
| CPTransformer | 0.2641 | [0.0820, 0.4651] | 0.9983 |
| BatteryMFormer | 0.1734 | [0.0960, 0.2535] | 1.0000 |
| ConvTimeNet | 2.7089 | [1.5692, 4.0004] | 1.0000 |
| DLinear | 0.9265 | [0.5600, 1.3269] | 1.0000 |

## 7. Cross-backbone aggregate

Equal-backbone aggregate relative-gain bootstrap: 14.144% with 95% CI [11.042%, 17.362%], P>0=1.0000.

## 8. Family sensitivity

Family-level and leave-one-family-out CSVs are stored under results/th1_cross_backbone_anchor/.

## 9. Horizon analysis

Horizon-specific gains at tau50/tau100/tau200 are stored in horizon_effects.csv; these are descriptive and are not a monotonicity gate.

## 10. Specificity controls

C1 constant-anchor and C2 within-domain-permuted-anchor results are analytical no-retrain diagnostics under controls/.

## 11. Failure cases

Negative backbone/fold/seed cells remain in summary_per_backbone_fold_seed.csv; no cells were dropped for quality.

## 12. Decision

**TH1_MODERATE_GENERALITY**. The completed panel contains 7 backbones; it remains below the locked strong-generality coverage gate because Mamba2 could not be invoked in this host session.

## 13. Claim boundary

The evidence supports a positive result across the completed compatible panel. It does not establish improvement for every architecture and does not replace the prompt's required >=8-backbone, >=6-family final generality panel.

Protocol problems recorded by the audit: 0.
