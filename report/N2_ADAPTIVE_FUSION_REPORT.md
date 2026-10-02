# N2 Adaptive Fusion Report

N2-C3_AMF applies a feature-wise sigmoid gate to absolute and deformation features before fixed projection with SOH. It has no hard routing and no metadata input.

The C2-to-C3 gain is `+0.020600` percentage points with `3/4` positive folds, so Gate F passes. C3's mean macro MAPE is `1.799754%`, the best in this N2 screen. The gate mean is `0.496585` with mean within-fold/cycle standard deviation `0.041214`; it is therefore not effectively constant. Descriptive correlations over fold/cycle summaries are `0.06570` with cycle index, `0.27150` with SOH, and `-0.32866` with deformation magnitude. These summaries show variation but do not identify an electrochemical mechanism.

C3 is the smallest candidate that passes a preregistered N2 gate in the single-seed matrix. The gain is modest and requires multi-seed confirmation before a paper-level claim.
