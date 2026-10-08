# M1 third-party attribution

`AuditSplitMamba2.forward` adapts the nonfused full-prefix calculation in the official [Mamba2 implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py), copyright (c) 2024, Tri Dao. Upstream is licensed under [Apache License 2.0](https://github.com/state-spaces/mamba/blob/main/LICENSE); a copy is provided in `licenses/MAMBA_APACHE_2_0.txt`.

The adapter shares an explicitly contiguous channel-first input to official `causal_conv1d_fn`, restricts unsupported caching/distributed configurations, and optionally passes unique per-cycle sequence identifiers to official `mamba_chunk_scan_combined` while preserving continuous local convolution. Official packages and kernels are external dependencies, not vendored or replaced. Their installed versions and source hashes are recorded in preflight and fit manifests. All other M1 model controls and audit orchestration are new project code.
