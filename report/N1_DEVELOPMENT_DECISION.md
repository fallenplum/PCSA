# N1 Development Decision

**Decision: N1_UNSUPPORTED.** P0 passed and all 16 P1 source-validation cells completed with seed 2024. No outer-test rows were materialized.

- Gate Q (C1 vs C0): **FAIL** — mean gain −2.118895 percentage points; 0/4 positive folds.
- Gate S (C2 vs C1): **FAIL** — relative mean gain +0.276663 pp on 3/4 folds, but chi R² and dq R² probes are negative; this is not sufficient semantic support and remains interpretability-only.
- Gate M (C3 vs C2): **FAIL** — mean gain −0.279632 pp; 1/4 positive folds; no expert collapse, but no reproducible improvement.

No architecture is locked. `N1-C0_DIRECT` is retained as the matched control record only. P2 multi-seed confirmation and P3 formal Li-ion LODO are explicitly skipped; their `SKIPPED.json` files record the same reason.

Decision evidence: `results/n1_dev/DEVELOPMENT_DECISION.json`, `results/n1_dev/development_fit_summary.csv`, `results/n1_dev/semantic_probe_summary.csv`, and the visual artifacts listed in `report/N1_DEVELOPMENT_REPORT.md`.
