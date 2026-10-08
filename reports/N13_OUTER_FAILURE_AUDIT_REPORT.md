# N13 — Post-hoc Outer Failure Audit

## Scope

This is a descriptive audit of completed, sealed N13 results. It trains no
predictor, changes no metric, and does not tune a correction using target
labels. Feature quartiles and support boundaries are computed exclusively
from each fold's source-training batteries. Target labels are used only to
describe the already observed failure.

## Findings

- SATF improves ordinary source-validation MAPE in 22/30 fold-seed pairs,
  but improves the held-out target in 17/30. Eleven pairs improve source
  validation while worsening the target. Their gain correlation is −0.236;
  folds share sources, so these 30 observations are not independent.
- In HUST, all three seeds and all 44 seed-averaged batteries worsen. This
  is not a single outlier or a small-domain averaging artifact.
- HUST SOH100 has median 1.093979, versus 0.964407 in source training.
  26/44 HUST batteries lie outside the source SOH100 min/max range and
  36/44 outside its 1st–99th percentiles. All are outside its 5th–95th range.
- HUST's recent and medium SOH slopes lie **inside** the source-training
  min/max and 1st–99th percentile ranges. Every HUST battery falls into the
  same source-defined medium-slope quartile. A simple slope extrapolation
  explanation is therefore unsupported.
- Mean HUST correction magnitude is 0.914123 SOH percentage points, below
  its source-validation correction magnitude (ratio 0.741). A large
  out-of-support correction is not demonstrated. Joint training changes
  the H0 core too, so the correction term alone cannot explain the failure.
- ISU has a different pattern: 47/142 batteries have slope-change values
  outside the source min/max range. A single shift type does not explain
  every target dataset.

## Architecture hypothesis, with limitations

The output is state anchored, but the encoder's SOH channel still contains
the absolute state offset. Removing the offset at the output does not make
the encoder insensitive to that offset. The HUST support difference makes
this an observable input-coordinate hypothesis worth testing; it does not
prove that state offset causes the HUST error.

Input centering is established prior art. NLinear subtracts the last input
value and restores it at the output, while RevIN removes and restores
instance statistics. We will treat centering as a strict diagnostic and
control, not claim it alone as a new CCFB-level architecture.

## Next experiment and stopping rule

N14 will keep the raw encoder, Transformer, direct head, optimizer and output
anchor identical. It compares absolute SOH inputs, mean-centered SOH inputs
and latest-state-centered SOH inputs. All have exactly the same parameters.
Screening will include genuinely unseen **source-internal** domains, whose
batteries are excluded from training and epoch selection. The outer target
remains sealed in this new experiment. This tests input centering and repairs
the screening weakness simultaneously, without revising the formal N13 result.

Advantage: the hypothesis has a measured support difference and a parameter-
matched test. Risks: centering may remove useful absolute-state information;
raw V/I/Q can retain domain identity; and the hypothesis was motivated after
outer evaluation. Confidence in the artifact findings is high; confidence
that the proposed transform improves generalization is low before N14.

## Primary references

- Gulrajani and Lopez-Paz, *In Search of Lost Domain Generalization*, ICLR
  2021: https://arxiv.org/abs/2007.01434. DomainBed distinguishes training-
  domain validation, leave-one-domain-out selection and target-oracle selection.
- Zeng et al., *Are Transformers Effective for Time Series Forecasting?*,
  AAAI 2023: https://arxiv.org/abs/2205.13504; official implementation:
  https://github.com/cure-lab/LTSF-Linear.
- Kim et al., *Reversible Instance Normalization for Accurate Time-Series
  Forecasting against Distribution Shift*, ICLR 2022:
  https://openreview.net/forum?id=cGDAkQo1C0p.
