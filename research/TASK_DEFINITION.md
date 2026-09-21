# Task definition lock

- Visible input: cycles 1–100 only.
- Prediction target: SOH trajectory from cycle 101 through the observed EOL.
- Statistical unit: physical battery first, then equal-weight dataset macro.
- Li evaluation: leave one verified dataset out; no target-domain adaptation.
- Cross chemistry: train/validate using eligible Li batteries only, then zero-shot evaluate Na-ion and Zn-ion separately.
- Primary metric: per-battery MAPE followed by dataset mean and equal-dataset macro mean.
- Uncertainty: 10,000-repeat hierarchical bootstrap after averaging the three optimization seeds within each physical battery.

Future SOH is label-only. Raw curves after cycle 100 are not retained in the paper corpus.

