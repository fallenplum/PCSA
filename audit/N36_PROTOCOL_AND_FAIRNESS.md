# N36 preregistration and fairness

## Fitting boundary

P0 uses source history, data integrity checks and synthetic forward/backward tests, without any forecasting or probe optimizer fit. The finalized N36_LOCK and all input/model/probe/training/gating source hashes are committed before the first P1 probe. No candidate, threshold, task or seed is changed from scores. Postfit P4 scripts report diagnostics and do not select forecasting models.

## Probe gate

For a hypothesis, one fixed estimator must show at least 2% domain-equal relative MAE reduction in all three GroupKFold test folds, for at least two taus including one at least100, across all four source task settings. The true signal must also beat the registered wrong correspondence control. This is more conservative than merely pooling 12 overlapping task folds. Only the three test domain sets within one task are disjoint. Repeated task/seed/taus are never counted as independent environments.

P1 no-signal opens A0/A1/A2/A4/A5/A11 only: 24 registered slots. Missing context/null/duplicate/order controls imply H2/H3 not established; there is no forced confirmation. Supported P1 opens all16 cells ×4tasks. Complete controls precede all gates.

## Architecture and parameter limits

All cells share exact initialized history/position/norm/direct head. Same-shape two-branch interventions also share all initial parameters. The learned operator is N35's fixed TCN, not the unconfirmed L5 candidate. Additive linear fusion and original SADT anchor are retained. A11 and A12 are legitimate single-path controls, not dormant parameter padding. Every active parameter count is within5% of A0. Touched tensor numel is not effective functional dimension; total and nonzero-gradient support are separately reported. Zero branches retain active bias/position parameters; Q7 gives a matched-dimension deterministic noise probe. Parameter matching does not imply matching optimization dynamics or FLOPs.

A5/A6 donors are same-domain, same-split, sorted-ID cyclic derangements; singleton groups block the whole control rather than borrowing another split/domain. A14 shuffles only valid within-battery cycle positions and recomputes early reference. A15 uses another battery's same-domain/split reference; it preserves source marginal reference availability but changes the joint delta distribution. It is not a mathematically perfect value-marginal-preserving intervention and cannot alone prove alignment causality.

P3 exact maximum full-control union is224 new fits (16×18−16×4), above the prompt's suggested126. Retaining all controls takes precedence over that recommendation; the48hour total GPU run wall-time budget remains hard. A budget-incomplete family is not confirmed. No P3 candidates means zero P3/P3b fits.

P3b is conditional only. It retains identical model parameters and forward: normalized cross-covariance weight .01; R2 also uses parameter-free reconstruction from latent first-three coordinates of historical mean channel change/reference with weight .01. These weights are predetermined, not tuned to validation scores. MI estimator and primary PCGrad are not enabled. Correlation is not physical independence.
