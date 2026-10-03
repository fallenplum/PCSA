# N3R Mamba2 Environment Audit

This audit records the repaired WSL environment used for the formal single-seed H1 run. The smoke check was executed in memory only; no smoke tensor or checkpoint was retained.

| Item | Value |
|---|---|
| WSL distribution | Ubuntu 24.04.4 LTS, WSL2 |
| Python | `/home/polaris/.venvs/tirex2/bin/python`, 3.12.3 |
| PyTorch | `2.8.0+cu126` |
| CUDA device | NVIDIA GeForce RTX 4060 Laptop GPU |
| mamba-ssm | `2.3.2.post1` |
| causal-conv1d | `1.7.0` |
| Mamba2 class | `mamba_ssm.modules.mamba2.Mamba2` |
| Mamba2 smoke | PASS; output shape `(2, 100, 128)`, finite values |
| Triton compiler | temporary pixi CUDA 12.6 / GCC environment |
| formal H1 status | COMPLETE; four folds, seed 2024 |
| outer test accessed | `False` |

The temporary pixi compiler environment exists only to support the WSL run and is deleted after GitHub verification. The persistent `mamba_ssm` and `causal-conv1d` packages remain in the WSL `tirex2` environment for reproducibility of the formal code path.
