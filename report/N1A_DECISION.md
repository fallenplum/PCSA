# N1A Decision

## Final status

**N1A_RAW_SUPPORTED**

## Evidence boundary

The single-seed, four-fold source-validation matrix passes the V0 reproduction gate. RAW voltage/current/capacity curves add `0.683255` percentage points of mean predictive gain beyond early SOH and improve all four folds. The trained V0 checkpoint also worsens by `1.241716` percentage points on mean MAPE when RAW is occluded.

Cycle features add `0.412365` percentage points beyond SOH, but their conditional increment after RAW is present is `−0.024156` percentage points with only 2/4 positive folds. SOH remains a dominant information source: removing it from V0 increases mean MAPE by `2.815347` percentage points, and adding it to RAW improves V2 by `0.161698` percentage points.

## Next experiment

The next controlled architecture should test a dual-scale raw electrochemical encoder with localized SOC/capacity patches or delta-curve tokens, a rich history backbone, and the direct trajectory decoder. The future-query decoder, hard SOH anchor, EOL-scaled time, and unvalidated physical-state bottleneck should not be restored.

## Limits

This is single-seed development evidence. Multi-seed confirmation is deferred and recorded in `results/n1a_confirmatory/SKIPPED.json`. The result supports incremental predictive information, not a biological mechanism or leakage claim.
