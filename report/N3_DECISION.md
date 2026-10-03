# N3 Decision

**Final status: `N3_TRANSFORMER_REMAINS_BEST_ON_DEVELOPMENT`**

The prior bare-mixer H1 implementation was structurally incomplete and has been superseded. The corrected four-layer residual Mamba2 uses the official `Block` residual-normalization path and reaches 1.925552% mean development MAPE, compared with H0's 1.827311%; only 1/4 folds improve. H2R also remains below H0.

The corrected H1 reverse diagnostic improves mean MAPE by 0.002536 pp, while shuffle worsens it by 0.002600 pp. This does not establish the proposed ordered-degradation state-space signature.

No multi-seed or formal outer-test result is claimed. H0 Transformer remains the retained development backbone.
