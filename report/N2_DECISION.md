# N2 Decision

## Final status

**N2_ADAPTIVE_FUSION_SUPPORTED**

## Decision

N2-C1_LEPE does not pass the localized morphology gate. N2-C2_ADME does not pass the deformation attribution gate because it improves over the dual-absolute parameter control on only 1 of 4 folds. N2-C3_AMF improves over fixed C2 fusion on 3 of 4 folds and has the best single-seed mean macro MAPE (`1.799754%`), so adaptive morphology fusion is the supported N2 mechanism.

## Core model recommendation

Carry C3's shared absolute/deformation morphology encoder and continuous fusion into the next architecture stage. Keep the direct trajectory decoder and observed SOH history. Treat the deformation branch as a predictive representation, not a mechanistic state.

## Deferred work

Multi-seed confirmation, formal outer-test/Li-ion LODO evaluation, confidence intervals, and architecture comparisons for the history backbone are deferred. The next controlled stage should keep the N2 encoder fixed while comparing history backbones.

## Evidence files

- `audit/N2_P0_STRUCTURAL_AUDIT.json`
- `results/n2_dev/summary.csv`
- `results/n2_dev/incremental_effects.csv`
- `results/n2_dev/per_horizon.csv`
- `results/n2_representation/summary.csv`
- `results/n2_gate_diagnostics/gate_by_cycle.csv`
