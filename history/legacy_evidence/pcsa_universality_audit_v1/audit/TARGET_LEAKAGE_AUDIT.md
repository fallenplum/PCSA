# Target Leakage Audit

## Final status

**FAIL — REPRESENTATION_LEVEL_TEST_LEAKAGE_REUSED_LORA_SPLIT_MISMATCH**

Head-level split checks passed: train/validation/test physical-battery indices are disjoint; LODO validation comes only from source families; held-out family appears only in test; A0-PM and PCSA share the same feature archive and split in every pair.

However, `prepared/*/features.npz` was copied from `experiments/bdtf_v1/blind_confirmation_multiseed_v2/seed*/seed*_moirai_lora_qv_r8_cycle_features.npz`. Those features use Battery-LoRA checkpoints trained on each old blind-confirmation `train` split. The current pooled and leave-one-family-out splits are different, so current test/held-out batteries can belong to the old LoRA train split. This violates Sections 7 and 12 of the prompt.

- Pooled test overlap with reused LoRA train: seed 42: 54/86, seed 2024: 55/86, seed 3407: 51/86.
- Stage 3 LODO overlap range: 33.3%–100.0% across 12 folds.
- Stage 4 overlap range: 40.0%–80.0% across selected fold-seed combinations.

Therefore all reported gains remain useful only as **contaminated descriptive head comparisons**. They cannot establish formal ID universality, OOD transfer, Type-I–IV mechanism routing, or support-aware readiness. Exact fold counts are recorded in `results/target_leakage_audit.json`.
