# N1 Development Screening

P0 structural audit passed. P1 uses seed 2024 on HUST, ISU_ILCC, RWTH, and MATR source validation only; outer-test rows were never materialized.

| Candidate | Mean MAPE (%) | Fold SD | Gain vs C0 (pp) | Better folds vs C0 | Parameters |
|---|---:|---:|---:|---:|---:|
| N1-C0_DIRECT | 1.851467 | 0.199140 | 0.000000 | 0/4 | 807652 |
| N1-C1_FQD | 3.970362 | 0.555568 | -2.118895 | 0/4 | 807652 |
| N1-C2_DSFQD | 3.693698 | 1.082958 | -1.842231 | 0/4 | 807652 |
| N1-C3_MOE_DSFQD | 3.973330 | 0.556423 | -2.121863 | 0/4 | 1600756 |

## Paired incremental effects

Positive gain means the later candidate has lower MAPE.

- **N1-C0_DIRECT → N1-C1_FQD**: mean gain -2.118895 pp; 0/4 positive folds; 4/4 negative folds.
  - HUST: -1.564028 pp (1.588149 → 3.152177)
  - ISU_ILCC: -2.207673 pp (1.887668 → 4.095341)
  - RWTH: -2.263867 pp (2.071167 → 4.335034)
  - MATR: -2.440009 pp (1.858886 → 4.298895)
- **N1-C1_FQD → N1-C2_DSFQD**: mean gain 0.276663 pp; 3/4 positive folds; 1/4 negative folds.
  - HUST: +1.073711 pp (3.152177 → 2.078465)
  - ISU_ILCC: +0.015372 pp (4.095341 → 4.079969)
  - RWTH: -0.023343 pp (4.335034 → 4.358378)
  - MATR: +0.040914 pp (4.298895 → 4.257981)
- **N1-C2_DSFQD → N1-C3_MOE_DSFQD**: mean gain -0.279632 pp; 1/4 positive folds; 3/4 negative folds.
  - HUST: -1.076412 pp (2.078465 → 3.154877)
  - ISU_ILCC: -0.031179 pp (4.079969 → 4.111148)
  - RWTH: -0.019797 pp (4.358378 → 4.378175)
  - MATR: +0.008860 pp (4.257981 → 4.249121)

## Gate results

| Gate | Status | Evidence |
|---|---|---|
| Q future query | **FAIL** | C1 mean gain -2.118895 pp; 0/4 positive folds |
| S semantic supervision | **FAIL** | C2 vs C1 mean gain 0.276663 pp; 3/4 positive folds; probe diagnostics saved |
| M sparse MoE | **FAIL** | C3 vs C2 mean gain -0.279632 pp; 1/4 positive folds; collapse=False |

## Probe boundary

The q/chi/dq probes are auxiliary diagnostics. q is source encoded SOH after source-train standardization; chi is the mean absolute standardized voltage-curve deformation from the first observed cycle; dq is q_k−q_{k−1}. These diagnostics do not identify chi as a specific electrochemical mechanism.

| Candidate/probe | Mean MAE | Mean RMSE | Mean R2 | Mean Spearman |
|---|---:|---:|---:|---:|
| N1-C2_DSFQD:chi | 0.027206 | 0.035596 | -1.207588 | n/a |
| N1-C2_DSFQD:dq | 0.028268 | 0.042205 | -1.260209 | 0.224669 |
| N1-C2_DSFQD:q | 0.090353 | 0.122345 | 0.984398 | n/a |
| N1-C3_MOE_DSFQD:chi | 0.034959 | 0.048098 | -3.052696 | n/a |
| N1-C3_MOE_DSFQD:dq | 0.038859 | 0.051527 | -2.580061 | -0.070730 |
| N1-C3_MOE_DSFQD:q | 0.101661 | 0.132286 | 0.982140 | n/a |

## Decision

**N1_UNSUPPORTED**. No candidate is locked for P2. C0 is retained as the matched control only. Because Gate Q fails, C2's relative improvement over C1 is not evidence that the proposed N1 future-query line is supported; P2 multi-seed and P3 formal LODO remain skipped.

Visual artifacts:

- `results/n1_dev/plots/N1_incremental_gain_waterfall.png`
- `results/n1_dev/plots/N1_HUST_representative_trajectories.png`
- `results/n1_dev/plots/N1_per_horizon_error.png`
- `results/n1_dev/latent_pca/N1-C2_DSFQD_latent_pca.png`
- `results/n1_dev/latent_pca/N1-C3_MOE_DSFQD_latent_pca.png
