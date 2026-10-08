# Source Masked-Risk Coefficient Audit

## Algebra

The existing prediction loss is a conventional point-normalized masked MSE:

`L_batch = sum_i sum_q m_iq * error_iq^2 / sum_i sum_q m_iq`.

Writing `n_i = sum_q m_iq` and `L_i = sum_q m_iq * error_iq^2 / n_i` gives

`L_batch = sum_i [n_i / sum_j n_j] * L_i`.

Thus the batch loss is not the sample mean of the battery losses. More valid
future queries give a battery more coefficient mass. The official MAPE is
averaged per battery and then per dataset, so these are distinct risk targets.
This distinction is not an implementation bug or proof that the original
loss is inferior.

## Source-only calculation

Only source-training trajectory masks are indexed in all ten folds. No
model, target prediction or target metric is used. We simulate 20,000 batches
of 32 batteries under sample-uniform and domain-uniform sampling, and compute
the coefficient mass induced by the actual 128-query masks. Replacement
sampling exactly matches a replacement sampler; its sample-uniform result is
a descriptive approximation to shuffled mini-batches.

Under domain-uniform sampling, each domain has nominal probability 1/9.
Nevertheless, the point-normalized loss coefficient divided by that nominal
mass ranges from **0.192947 to 2.793902** over fold/domain combinations.
UL_PUR's ratio is 0.193–0.255 in the folds where it is a source.

For the HUST outer fold, whose sources exclude HUST:

| Source domain | Mean valid future queries | Sampling mass | Loss coefficient mass |
|---|---:|---:|---:|
| ISU_ILCC | 27.047 | 0.1111 | 0.1994 |
| MATR | 18.903 | 0.1111 | 0.1473 |
| MICH | 6.407 | 0.1111 | 0.0515 |
| UL_PUR | 3.500 | 0.1111 | 0.0283 |

Coefficient mass is not a gradient norm: error magnitudes, parameter
Jacobians and optimizer state can further alter a domain's influence.

## Next controlled experiment

N15 compares the locked N14 absolute-prefix H0 control with the same model
and sample-uniform loader under per-battery normalized masked MSE. The
architecture, parameter count, initialization, raw/physical input, output
anchor, optimizer and epoch-selection metric remain identical. The only
change is reduction order. Baseline fits are reused exactly; twelve new fits
cover four source-internal holdout tasks and three seeds. No domain-equal
loss or domain-uniform sampler is added.

Advantage: this is a directly measurable estimator distinction and needs no
new capacity. Risk: equal battery weights can worsen long-life prediction,
and battery-equal MSE still differs from dataset-equal MAPE. Confidence in the
algebra and recorded coefficient calculation is high; confidence in a
forecasting improvement is low before N15.
