# N7 Git Provenance

- Parent branch: `codex/n6-baseline-preserving-lifetime-shape-decoder`
- Parent commit before N7: `6da283e2eebf4289213055113bbd8682b682aaf8`
- Backbone: `src/models/n1_history_query/model.py::N1HistoryQueryModel` (`N1-C0_DIRECT`)
- Input contract: `N1A-V4_SOH_RAW`
- Data loader: `scripts/run_n1a_input_attribution.py::AttributionDataset`
- Pretraining source: source-train batteries only, per development fold
- Fine-tuning target: direct masked SOH trajectory MSE
- Outer test accessed: `False`
- Multi-seed: deferred
