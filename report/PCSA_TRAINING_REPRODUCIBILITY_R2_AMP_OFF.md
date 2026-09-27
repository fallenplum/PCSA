# PCSA Training Reproducibility R2 AMP-off Diagnostic

- classification: **INCOMPLETE**
- complete repeats: 0/3
- validation K100 MAPE (%): none
- max-min repeat range (pp): None
- outer test: sealed; no test metric was read.

## Fingerprint equality

- initialization: `False`
- initial_trainable_state: `False`
- train_index_order: `False`
- first_epoch_sampler_order: `False`
- first_five_batches: `False`
- first_forward: `False`
- post_first_step_parameters: `False`

This diagnostic uses strict deterministic flags with AMP disabled. It is not a replacement for the historical AMP-on protocol; it only tests whether disabling AMP removes the strict-mode failure or repeat drift.
