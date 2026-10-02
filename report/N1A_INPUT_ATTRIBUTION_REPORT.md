# N1A Input / Representation Attribution Report

## Protocol

N1A retrained the unchanged `N1-C0_DIRECT` graph on the four source-validation folds with seed `2024`. The five variants differ only by zeroing removed standardized modalities after source-train normalization. The coordinate channel remains in every variant. No outer-test row was materialized.

The primary metric is source-validation equal-dataset battery-macro K=100 future trajectory MAPE. The V0 reproduction gate passed with a maximum absolute difference of `3.72e-11` percentage points from the locked N1-C0 fold values.

## Primary matrix

| Variant | Inputs | Mean MAPE (%) | HUST | ISU_ILCC | RWTH | MATR |
|---|---|---:|---:|---:|---:|---:|
| V0 FULL | RAW + COORD + Q + CF | 1.851467 | 1.588149 | 1.887668 | 2.071167 | 1.858886 |
| V1 SOH ONLY | COORD + Q | 2.510566 | 2.510093 | 2.083517 | 2.849534 | 2.599120 |
| V2 RAW ONLY | RAW + COORD | 1.989009 | 1.941509 | 1.833194 | 2.107207 | 2.074127 |
| V3 SOH + CF | COORD + Q + CF | 2.098201 | 1.922666 | 1.944780 | 2.402233 | 2.123124 |
| V4 SOH + RAW | RAW + COORD + Q | 1.827311 | 1.614474 | 1.758168 | 2.078904 | 1.857699 |

All cells use 807,652 instantiated and trainable parameters; the active C0 path contains 690,784 parameters. The full run table is `results/n1a_input_attribution/summary.csv`.

## Conditional contrasts

The convention is `gain(A → B) = MAPE(A) − MAPE(B)`; positive values favor B.

| Contrast | Mean gain (pp) | Positive folds |
|---|---:|---:|
| RAW given Q: V1 → V4 | +0.683255 | 4/4 |
| CF given Q: V1 → V3 | +0.412365 | 4/4 |
| CF given Q+RAW: V4 → V0 | −0.024156 | 2/4 |
| RAW given Q+CF: V3 → V0 | +0.246734 | 4/4 |
| Q given RAW: V2 → V4 | +0.161698 | 4/4 |
| V0 → best(V3,V4) | +0.024156 | 2/4 |

The RAW gate is met strongly: the mean conditional gain is above `0.05` percentage points and all four folds improve. The CF gate is also met beyond SOH. Once RAW is present, the extra CF columns do not show a reproducible positive increment in this single-seed matrix.

## Answers to the attribution questions

1. **V0 reproduces C0.** The four observed values match the locked N1 values within `3.72e-11` pp.
2. **SOH-only forecasting is weaker but useful.** V1 reaches `2.510566%` mean MAPE.
3. **RAW-only forecasting is competitive.** V2 reaches `1.989009%`, better than V1 but above V0/V4.
4. **RAW curves add information beyond SOH.** V1→V4 is positive on 4/4 folds with `+0.683255` pp mean gain.
5. **Cycle features add information beyond SOH.** V1→V3 is positive on 4/4 folds with `+0.412365` pp mean gain.
6. **The CF increment after RAW is not established.** V4→V0 is `−0.024156` pp and positive on only 2/4 folds.
7. **The trained full model relies most on Q and RAW under occlusion.** Removing Q raises mean MAPE by `2.815347` pp; removing RAW raises it by `1.241716` pp; removing CF raises it by only `0.044702` pp.
8. **The latent naturally encodes qK and early slope.** Post-hoc validation R² averages are `0.9948` for qK and `0.9156` for early slope in V0. The lifetime probe is moderate (`0.7468`). The future-trajectory PC1 probe is unstable and negative on average under the fixed diagnostic construction, so no strong geometry claim is made.
9. **The task contains measurable extra electrochemical information beyond SOH.** V1 is clearly worse than V4 and the locked full model; SOH remains an important component.
10. **Supported path: PATH A.** RAW has a clear single-seed conditional signal. The evidence also supports retaining a compact cycle-feature descriptor only when it is justified by the next controlled experiment; its incremental value after RAW is not established here.
11. **Next architecture.** Test a dual-scale electrochemical encoder with localized SOC/capacity patches or delta-curve tokens, a rich history backbone, and the direct horizon-specific trajectory decoder. Preserve the legal SOH history and avoid restoring the failed future-query decoder.
12. **Do not carry forward.** Do not carry forward the future-query decoder, hard SOH anchor, EOL-scaled time, or an auxiliary physical-state bottleneck based on the present evidence. Do not describe latent coordinates as physical states.

This report is single-seed development evidence. Multi-seed confirmation is recorded as skipped in `results/n1a_confirmatory/SKIPPED.json` in accordance with the current run order.
