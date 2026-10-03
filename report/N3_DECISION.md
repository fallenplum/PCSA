# N3 Decision

**Final status: `N3_TRANSFORMER_REMAINS_BEST_ON_DEVELOPMENT`**

H0 Transformer remains the retained single-seed development baseline with mean dataset-macro MAPE 1.827311%. The repaired H1 Mamba2 run is valid but reaches 1.965823% and improves on 0/4 folds. The capacity-matched H2R run reaches 1.952272% and improves on 1/4 folds. Neither candidate passes the mean accuracy gate.

H1 reverse-content and shuffle diagnostics improve rather than degrade mean MAPE, so this screen does not support the proposed ordered-degradation state-space signature. Full history remains best for H1 on the mean window diagnostic, but its margin over late windows is small.

No multi-seed or formal outer-test result is claimed. The next evidence needed for publication-level selection is independent seed confirmation followed by a sealed outer evaluation.
