# Preserved negative and conditional findings

- Full PCSA does not improve every Li dataset: MICH and Stanford_2 are negative; RWTH is approximately neutral.
- Zn-ion has a positive point estimate but its paired 95% interval crosses zero.
- A source-support-distance gate failed to repair Stanford negative transfer and harmed a positive domain.
- No single PCSA component has a stable universal mechanism interpretation.
- NoPattern is inconclusive on Li, beneficial relative to Full on Na, and harmful on Zn.
- RelativeOnly and the stage mechanism did not meet the selected multi-seed stability gates.
- Within-family pattern shuffling did not support battery-specific pattern identity as the main mechanism.
- Multiplicative GRU residual was not superior to additive residual.
- The historical GRU residual did not beat A0-PM on Stanford and is retired from the final model.
- Earlier universality results reused a mismatched LoRA split; they are descriptive contaminated evidence only.
- Historical three-fold baselines cannot substitute for the current 10-dataset three-seed protocol.
- TimesNet is absent from the auditable codebase and is not silently replaced by a surrogate.
