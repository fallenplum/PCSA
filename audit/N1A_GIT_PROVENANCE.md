# N1A Git Provenance

This audit records the provenance boundary before the N1A C0 input attribution experiment.

| Item | Value |
|---|---|
| Experiment branch | `codex/n1a-c0-input-attribution` |
| Local parent ref | `codex/finalize-pcsa` |
| Local parent SHA | `423e308aaa97f5bbc8ed2cc848adbebc75a6c291` |
| Previous N1 remote artifact SHA | `1165e154768d72a2e51c300a99c75fee7f4385af` |
| PCSA push parent SHA | `16d142916426f24978bd7050f3dcf31d2cc35500` |
| N1A result push remote | `pcsa` → `https://github.com/fallenplum/PCSA.git` |
| N1A result branch | `codex/n1a-c0-input-attribution` |
| Working tree before N1A | Dirty; 28 pre-existing entries were retained and not staged by this experiment |
| N1 candidate config SHA256 | `9645da68e46d802574000c51975d7eefa27a8bf3123d3de22ebbe693db458247` |
| N1 architecture lock SHA256 | `b17f84449102f278a38b466ed5fb8f0f5c1e1d28a1c0ac01cda7618c78c25ee7` |

## Exact C0 source files

The retrained `N1A-V0_FULL` uses the unchanged N1-C0 implementation and contract from:

- `scripts/run_n1_candidate_screen.py`
- `src/models/n1_history_query/model.py`
- `configs/N1_CANDIDATE_CONFIG.json`
- `configs/N1_ARCHITECTURE_LOCK.json`
- `src/paper_bdtf/core.py`
- `data/paper_canonical_data_v1/MANIFEST.json`

The N1A runner only applies normalized-space zero masks to the input tensors. It does not alter the C0 model graph, loss, evaluator, split, seed, optimizer, or interpolation rule.

## Scope boundary

Only source-train and source-validation rows are materialized by the N1A runner. The formal outer-test rows are counted in manifests for auditing but are never read by the training or validation data loaders.
