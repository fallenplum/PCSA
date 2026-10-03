# N3 Mamba2 Report

`mamba_ssm` was not importable in the locked `tslib` environment. A normal compatible install of `mamba-ssm==2.2.4` was attempted through the local proxy, but wheel metadata failed because the build environment lacked the required CUDA toolchain (`nvcc`/`bare_metal_version`). No homemade substitute was used. All four H1 cells are recorded as `NOT_RUN_DEPENDENCY_FAILURE`; therefore H1 has no MAPE, gate, or sequence-statistics result.

This is a dependency-completeness limitation, not evidence that Mamba2 is inferior or superior to Transformer.
