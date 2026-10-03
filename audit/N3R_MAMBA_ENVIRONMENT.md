# N3R Mamba2 Environment Audit

| Item | Value |
|---|---|
| WSL | Ubuntu 24.04.4 LTS, WSL2 |
| Python | 3.12.3 (`/home/polaris/.venvs/tirex2/bin/python`) |
| PyTorch | 2.8.0+cu126 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| mamba-ssm | 2.3.2.post1 |
| causal-conv1d | 1.7.0 |
| Mamba2 class | `mamba_ssm.modules.mamba2.Mamba2` |
| residual wrapper | `mamba_ssm.modules.block.Block` |
| final normalization | official MixerModel residual carry plus LayerNorm |
| CUDA smoke | PASS; history `[2,100,128]`, query `[2,128]`, finite values |
| formal status | corrected residual H1 complete, four folds, seed 2024 |
| outer test | not accessed |

The formal run used the persistent WSL environment. No smoke tensor or checkpoint was retained as a smoke artifact. Formal checkpoints and latent arrays are temporary and are removed after result validation and GitHub push.
