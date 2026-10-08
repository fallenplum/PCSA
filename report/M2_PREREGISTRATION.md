# M2.0 preregistration — Anchored Mamba2 × Trend–Horizon Correction Transfer

Frozen before any new M2 formal fit. The user-specified M2 protocol supersedes earlier M0/M1 stage gates only for this readout-transfer experiment. No M1 selective-state transition extension is implemented.

B0: immutable M1 R2_NO_SSM direct anchored head, audited historical reuse. B1: same backbone plus original N13 5→32→1 generic correction (trend coordinates zero). B2: same network and initial weights, observed K100 trend coordinates enabled. B3: immutable complete M1 split-path Mamba2 with identical trend correction. All candidates are trained from shared random initialization; no selected baseline warm start.

Network: Linear(5,32), GELU, Dropout(0.1), zero-initialized Linear(32,1). Nominal correction parameters 225; generic B1 has 96 first-layer weights functionally inactive. B1/B2 differ only in the three observable trend inputs. Native correction Dropout uses checkpointed independent CUDA RNG seed+13000 to preserve the backbone RNG sequence. The zero correction is added after the immutable anchored M1 queries, retaining exact zero-start FP16 output; mathematically this is an encoded SOH residual. This is a transfer of N13's correction graph/features, not a bitwise replay of its old Transformer training path.

Source data and evaluator are immutable M0/M1 dependencies: K100 RAW+SOH, true SOH100 anchor, same position/pooling/direct head, fixed 128 query interpolation to 5000, future-only FP32-safe masked MSE under AMP training, source-validation domain-macro MAPE selection. Statistics use source train only. Four configurations HUST/ISU_ILCC/RWTH/MATR; outer and Na/Zn remain sealed. Labels never select trend windows, correction capacity, losses, RNG rules or gates.

## Frozen gates

M2.0 uses seed2024 and 12 new fits. B2 vs B1 mean gain ≥0.01pp; B2 vs B0 ≥0.03pp. Both comparisons must improve at least 3/4 configurations, have worst configuration mean regression ≤0.15pp, improve at least 50% of unique batteries, and have strictly positive median battery gain. Tie tolerance 1e-9pp. Each battery is averaged across its available configurations and seeds and receives one vote; primary MAPE remains equal domain weight within configuration, then equal configuration and seed weight. The incremental 0.01pp allocation margin is below historical N13's ≈0.024892pp gain; the total 0.03pp margin follows earlier resource criteria. Neither margin is a statistical significance threshold.

M2.1 is forbidden unless every M2.0 check passes. If authorized, add seeds42/3407, 24 new fits, reuse seed2024 without refit. Apply the same margins/battery/fold safeguards plus ≥9/12 positive pairs and ≥2/3 positive seed means. All fit budgets max40 epochs, patience10, batch32, AdamW lr0.0003/wd0.0001, clip1, no restart/pretraining, one GPU.

B3 is diagnostic and cannot rescue a failed B2 gate. Audited existing full-Mamba direct-head results are context only. A descriptive difference-in-differences can compare trend gains under full and reset backbones, but the absence of a full-Mamba generic correction arm prevents a complete trend-specific factorial interaction claim.

## Advantages

Paired architecture/initialization/batch order, original N13 features and network, zero-start correction, audited baseline reuse, frozen gates, unique-battery safeguard, conditional serial confirmation.

## Risks and limits

Repeated source-validation reuse creates selection bias; four configurations share 56 physical batteries. One screening seed does not establish optimization stability. Equal nominal parameters do not equal functional capacity when inputs are zero. Adding a trainable correction changes joint gradient clipping and optimization as intended; preserving backbone RNG does not make trained trajectories identical. Future intervals have conditional unequal support. Full-Mamba versus reset comparisons alone cannot establish SSM/trend interaction or physical degradation-state mechanisms. No outer generalization or significance claims are authorized.

## Baseline numerical replay amendment, before new formal fits

Existing complete-Mamba Direct Head context replay differed by 1.600891748054778e-7pp in a per-battery metric. The initial 1e-9 tolerance was too strict for this FP32 replay. Three failed attempts are retained. No new formal fit occurred. All baseline numerical metrics must match within 1e-5 absolute tolerance (1000 times below the smallest gate margin). Historical baseline CSV/metrics and all research gates are unchanged. The actual maximum discrepancy is retained for every replayed cell.

The original B0/HUST replay had zero difference. Its old-protocol copied record was archived before final audit rather than mutating its provenance. The stale-record hash rejection is retained; it also occurred before any new formal fit.
