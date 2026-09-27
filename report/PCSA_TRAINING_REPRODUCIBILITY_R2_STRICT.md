# PCSA Training Reproducibility R2 Strict Deterministic

## Strict repeat gate

- classification: **PASS_STRICT**
- complete repeats: 3/3
- validation K100 MAPE (%): 1.971570145, 1.971570145, 1.971570145
- max-min repeat range (pp): 0.0
- outer test: sealed; no test metric was read.

## Fingerprint equality

- initialization: `True`
- initial_trainable_state: `True`
- train_index_order: `True`
- first_epoch_sampler_order: `True`
- first_five_batches: `True`
- first_forward: `True`
- post_first_step_parameters: `True`

Strict settings were applied with an explicit, recorded interpolation fallback: PyTorch 2.4.1+cu121 has no deterministic CUDA implementation for `upsample_linear1d_backward_out_cuda`, so the affected align-corners=True interpolation was replaced by a fixed cached weight-matrix multiplication. The unsupported-op stack is preserved in the failed strict and AMP-off diagnostic directories. CUBLAS_WORKSPACE_CONFIG=:4096:8, deterministic algorithms enabled, cuDNN deterministic mode enabled, benchmark disabled, and TF32 disabled.

The current-source gate used `results/pcsa_reproducibility_r2/strict_repeat_r2_trainmean_source` and probe source hash `486d36b75e70667181576cf3fdbee1898c4dd6fa1dbe8c5268a14902befca2b5`.

If this gate passes, this mode is the candidate MECHANISM_EXECUTION_MODE_R2. If it fails, the prompt permits only the diagnostic AMP-off repeats before structural decomposition.
