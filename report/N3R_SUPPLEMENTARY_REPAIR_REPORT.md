# N3R Supplementary Repair Report

## Scope

H2R was already completed with the capacity-matched local/recent plus long-history residual architecture. H1 had a separate implementation defect: four bare Mamba2 mixers were directly concatenated without the official residual carry and per-layer normalization. This report supersedes the earlier H1 section with the corrected residual implementation. H0, H2 and H2R were not rerun.

## Corrected H1 implementation

The corrected H1 uses four official `mamba_ssm.modules.block.Block` layers. Each Block applies Pre-Norm, calls the official `mamba_ssm.modules.mamba2.Mamba2`, returns the residual branch, and passes that residual to the next layer. Mixer output dropout is applied before the next residual accumulation. The final branch uses the official MixerModel residual addition and LayerNorm. Official output projection initialization rescaling is retained. H1 does not use learned position embeddings.

## Results

| Variant | Mean MAPE (%) | H0→variant gain (pp) | Positive folds | Active parameters |
|---|---:|---:|---:|---:|
| H0 Transformer | 1.827311 | reference | reference | 690,784 |
| Corrected H1 residual Mamba2 | 1.925552 | −0.098241 | 1/4 | 618,640 |
| H2R capacity-matched residual | 1.952272 | −0.124961 | 1/4 | 660,192 |

Corrected H1 fold MAPE values are HUST 1.742775%, ISU_ILCC 1.992768%, RWTH 2.025529%, and MATR 1.941137%. Only RWTH improves over H0.

The corrected H1 history backbone has 470,832 parameters; H0 history has 542,976. The H1 total instantiated count is 631,440 because the inherited compatibility position tensor remains frozen and unused in the forward path.

## Diagnostics

Reverse content improves corrected H1 mean MAPE by 0.002536 pp in all four folds. Shuffle content worsens mean MAPE by 0.002600 pp in all four folds. This does not provide the requested pattern in which both reverse and shuffle degrade.

Corrected H1 window means are FIRST_25 2.412338%, FIRST_50 2.156686%, LAST_10 2.156845%, LAST_25 2.111448%, LAST_50 2.005128%, QUARTER_2 2.005402%, QUARTER_3 1.950989%, and FULL_100 1.925552%. Full history is best, but the margin over LAST_50 is limited.

## Decision

The implementation defect is fixed and the corrected formal experiment is complete. Corrected H1 still does not pass the mean accuracy gate, so H0 Transformer remains the retained development backbone. Multi-seed confirmation and outer-test evaluation remain open.
