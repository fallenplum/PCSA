# N3R Residual Mamba2 Structural Audit

- [x] Four official `mamba_ssm.modules.block.Block` layers.
- [x] Each Block receives the previous residual branch and performs official Pre-Norm before Mamba2.
- [x] Mixer output dropout is applied before the next residual accumulation.
- [x] Final residual addition and LayerNorm follow the official `MixerModel` path.
- [x] H1 has no learned position embedding in its forward path.
- [x] Same cycle encoder, masked mean pooling, direct decoder and development folds as H0.
- [x] No homemade Mamba implementation or fallback was used.

The corrected H1 formal result is recorded in `results/n3_dev/N3-H1_MAMBA2_summary.csv`.
