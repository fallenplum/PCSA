# N5 Git Provenance

- Repository: fallenplum/PCSA
- Parent branch: codex/n4r-optimization-vs-readout-capacity
- Parent SHA: 924d499cb262683e982b959df5748a97f990ac96
- Current branch: codex/n5-future-trajectory-geometry-audit
- Current local SHA before final commit: 51dadb51186b1b6a643f9db19050b7bba5e68240
- Working tree before final commit: contains N5 artifacts pending commit
- Python: 3.11.14
- NumPy: 1.26.4
- scikit-learn: 1.7.2
- PyTorch: 2.4.1+cu121
- Target extraction: scripts/run_n1a_input_attribution.py::AttributionDataset, fields soh_trajectory and trajectory_mask
- Absolute target conversion: encoded target * 0.2 + 0.8
- Query anchors: round(linspace(100, 4999, 128)), first 100, last 4999
- Source folds: HUST, ISU_ILCC, RWTH, MATR
- Outer test accessed: False

## Protocol boundary

## Fold split hashes

- HUST: source split SHA256 34a21b759c927f786484b3fb96aeda7d987759e2402657b8601832e56ab838c6
- ISU_ILCC: source split SHA256 6f4493ab125507730101ccd23d70c28e3ab97f93a05446106441af1b47e59640
- RWTH: source split SHA256 ab0a2aae6ff4d05b27f81587fa80d913714d5d9838e3932849b40be679b9731e
- MATR: source split SHA256 603a654838cf6bd1f071e9853a9c7187b2a7913bcb69c34520d15574e82b8089

The prompt requires PCA/prototype fitting on source-train rows with all 128 anchors valid and forbids target imputation. The target audit found zero such rows in every fold; all geometry-fitting objects were therefore withheld.
