# PCSA Training Reproducibility R2

## R1 exact-repeat gate

- classification: **FAIL**
- complete repeats: 5/5
- validation K100 MAPE (%): 2.026832196, 1.985680644, 1.964315759, 1.967630984, 2.022400840
- max-min repeat range (pp): 0.0625164367855433
- outer test: sealed; no test metric was read.

## Fingerprint gate

- initialization: `True`
- initial_trainable_state: `True`
- train_index_order: `True`
- first_epoch_sampler_order: `True`
- first_five_batches: `True`
- first_forward: `True`
- post_first_step_parameters: `False`

## Interpretation

The gate thresholds are engineering thresholds from the R2 protocol, not statistical significance thresholds.
If this result is FAIL, the next permitted phase is R2 strict deterministic mode; no structural mechanism decomposition is opened before that gate.
