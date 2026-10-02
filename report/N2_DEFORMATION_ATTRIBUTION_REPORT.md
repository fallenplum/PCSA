# N2 Deformation Attribution Report

N2-C2_ADME uses a shared localized encoder for the absolute curve and a deformation view formed by subtracting the mean of cycles 1–5 from RAW voltage/current/capacity. The coordinate channel is copied unchanged. N2-C2R_DUALABS uses the same shared encoder twice on the absolute curve with distinct type embeddings and fixed fusion.

| Contrast | Mean gain (pp) | Positive folds | Interpretation |
|---|---:|---:|---|
| C1 → C2 | +0.063345 | 2/4 | insufficient alone |
| C2R → C2 | +0.019810 | 1/4 | deformation gate fails |

The C2 control result prevents a deformation-specific claim: the absolute-plus-delta model does not improve over the extra-branch absolute control consistently across folds. The representation audit still shows that the delta branch is nontrivial: mean cosine(abs, second) is approximately `0.159` for C2 and `0.244` for C3, while C2R's two absolute branches are approximately `0.998`. This verifies representational difference without assigning a physical meaning to latent dimensions.
