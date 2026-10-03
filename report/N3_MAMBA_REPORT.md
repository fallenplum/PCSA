# N3 Mamba2 Report

The original Windows environment could not import Mamba2 because the CUDA build toolchain was unavailable. This dependency gap was repaired in WSL2 with the actual `mamba_ssm.modules.mamba2.Mamba2` implementation. The in-memory CUDA smoke output was `(2, 100, 128)` with finite values; no homemade substitute was used.

The formal single-seed H1 run completed on all four development folds. Mean dataset-macro MAPE is **1.965823%**, compared with H0's **1.827311%**; all four H0→H1 fold gains are negative. H1 therefore fails the accuracy gate.

The order diagnostic also fails the proposed state-space signature: reversing the content improves H1 mean MAPE by 0.009303 pp and shuffling improves it by 0.002947 pp. H1 does not provide evidence that ordered degradation dynamics improve prediction in this protocol.

Full environment details and file-level provenance are in [N3R_MAMBA_ENVIRONMENT.md](../audit/N3R_MAMBA_ENVIRONMENT.md) and [N3R_SUPPLEMENTARY_REPAIR_REPORT.md](N3R_SUPPLEMENTARY_REPAIR_REPORT.md).
