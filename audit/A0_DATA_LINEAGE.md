# A0 data lineage audit

- protocol: `A0_PHYSICAL_STATE_IDENTIFIABILITY_AUDIT`; seed: `20261001`
- canonical corpus: `corpus.npz`; shape: `[701, 100, 4, 300]`
- channel order: `voltage, current, capacity, normalized_coordinate`; the fourth channel is called normalized within-cycle coordinate ξ.
- only source-train/source-validation rows from the four development configurations were analyzed; held-out test rows were excluded from all outputs.
- future raw curves after K=100 are absent; future SOH is label-only for diagnostics.
- `q_model` is the loader's EOL-threshold-normalized SOH coordinate. All selected Li-ion dataset IDs use the loader's 0.8 threshold rule, so `q_physical = 0.8 + 0.2*q_model` is a deterministic interpretation mapping.
- CE/EE zeros are invalid-cycle sentinels and are excluded through `ce_valid_mask`/`ee_valid_mask`.
- X3 is treated as a within-battery capacity-profile deformation diagnostic; cross-battery physical-unit comparability is not claimed.
- X4 is disabled because the canonical manifest lacks an explicit pointwise charge/discharge correspondence contract; sign and monotonicity checks alone do not prove it.

## Audited files and hashes
- `scripts\build_paper_canonical_corpus.py`: `56eb564e895b1f2a5536b1bfcc73e1ea63879e18b185d98fac1ea8c535087cc5`
- `research\DATA_PROVENANCE.md`: `8a337bb76a26bef5b27b2194e29a34fcc833734031f2c67a0c0542f1dff70840`
- `audit\BASELINE_DATA_DEPENDENCY_AUDIT.json`: `b226568f8be706231547568045e556af7e5a2eb41b4db2eec59aec877890d7a5`
- `baselines\BatteryMFormer\data_provider\data_loader_soh_optimized.py`: `51c59ba1f9d7324950c0030b2456b2d637d65590e9794d109bc12d1d67c1bf8a`
- `baselines\BatteryMFormer\models\BatteryMFormer.py`: `738c908a79edc64ceea6d235a1adecb67c7e03f022bbe76a5594000521a4f394`

## SOH mapping
The historical loader explicitly applies `(SOH - eol_threshold) / (1 - eol_threshold)` before writing `soh_input` and `soh_trajectory`. A0 therefore uses q as the materialized normalized capacity-health coordinate and does not relabel it as raw physical SOH.

## Leakage boundary
All normalization, reference curves, target geometry and Ridge selection are fit from source-train batteries. Validation labels are used only once for diagnostics; no test split is read into an A0 output.
