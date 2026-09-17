# Relative-PCSA Selected Multi-Seed Confirmation Report

## Executive decision

- Relative coordinate gate: **RELATIVE-COORDINATE-MULTISEED-PARTIAL**
- Stage mechanism gate: **STAGE-MECHANISM-MULTISEED-NOT-CONFIRMED**
- Pattern context gate: **PATTERN-CONTEXT-MULTISEED-PARTIAL**
- Stanford: **FULL-PCSA-NEGATIVE-TRANSFER-CONFIRMED-RELATIVE-MITIGATION-NOT-CONFIRMED**
- Mechanism narrative: **EMPIRICAL-METHOD-ONLY**
- MATR cost gate: **MATR-MULTISEED-NOT-YET-NEEDED** (not run)

The selected multi-seed experiment is complete. The seed-2024 artifacts were reused without retraining; four new split-specific LoRAs, four feature archives, and twenty validation-selected heads were trained. New outer-test predictions were opened only after all 20 heads were locked. The negative multi-seed result is retained: the proposed RelativeOnly mechanism does not reproduce consistently across seeds.

## Leakage and protocol audit

- Preflight: `RELATIVE-PCSA-MULTISEED-PREFLIGHT-PASS`; LoRA-train IDs equal head-train IDs and are disjoint from validation and outer-test IDs.
- Folds remained locked to fold0/HUST and fold2/Stanford.
- All head selections used validation only and `--skip-test`; `VALIDATION_LOCK_COMPLETE.json` records 20/20 locked heads before outer opening.
- `OUTER_ONE_SHOT_AUDIT.json` records immutable prediction hashes and no outer-driven selection.
- Cross-family donors supplied only pattern vectors; donor labels were not accessed and model parameters were not updated.
- Contaminated lineage roots were not used as formal evidence.

## Table A — 3-seed selected-fold results (MAPE %)

| Family | Model | Seed42 | Seed2024 | Seed3407 | Mean | Std |
|---|---|---|---|---|---|---|
| HUST | A0-PM | 8.5490 | 10.6782 | 10.4739 | 9.9004 | 1.1748 |
| HUST | Full | 8.2060 | 5.3254 | 10.0218 | 7.8511 | 2.3682 |
| HUST | RelativeOnly | 8.0608 | 5.3685 | 6.8005 | 6.7433 | 1.3470 |
| HUST | NoStage | 8.8199 | 5.5470 | 5.3253 | 6.5641 | 1.9567 |
| HUST | NoPattern | 10.2855 | 8.4074 | 9.7984 | 9.4971 | 0.9746 |
| Stanford | A0-PM | 3.9360 | 2.8511 | 2.4939 | 3.0937 | 0.7511 |
| Stanford | Full | 4.9111 | 6.0150 | 4.6295 | 5.1852 | 0.7323 |
| Stanford | RelativeOnly | 6.4681 | 4.8084 | 4.9719 | 5.4161 | 0.9147 |
| Stanford | NoStage | 5.3263 | 6.2941 | 4.9100 | 5.5101 | 0.7101 |
| Stanford | NoPattern | 4.9582 | 6.1277 | 4.5046 | 5.1968 | 0.8374 |

## Q1 — Does RelativeOnly stably outperform Full?

**No.** RelativeOnly wins only 3/6 fold-seed cells: HUST 2/3 and Stanford 1/3. Its mean Full-minus-RelativeOnly effect is 0.4384 pp. The physical-battery hierarchical bootstrap macro effect is 0.4384 pp (95% CI [0.3502, 0.5265]), but this macro combines a positive HUST effect with a significantly negative Stanford effect. Therefore the pre-registered 5/6 and Stanford-direction conditions fail.

## Q2 — Does RelativeOnly stably mitigate Stanford negative transfer?

**No.** Full is worse than A0-PM in 3/3 Stanford seeds, confirming Full-PCSA negative transfer in this domain. RelativeOnly is better than Full in only 1/3 seeds, so the simplification is not a stable mitigation. Because NoAnchor was not rerun multi-seed, no causal claim about anchor is made.

## Q3 — Is the stage late-life benefit stable?

**No.** NoStage is worse than Full in 5/6 cells, but the two-family macro effect is -0.4810 pp and the hierarchical macro effect is -0.4810 pp (95% CI [-0.5952, -0.3650]). The large seed3407/HUST reversal dominates the macro result. The late-minus-early directional condition holds in most seed-family cells, but the overall mechanism gate still fails.

## Q4 — Is the visible-pattern structural gain stable?

**Partially.** NoPattern is worse than Full in 4/6 cells. The mean structural effect is 0.8288 pp; hierarchical macro effect 0.8288 pp (95% CI [0.7569, 0.9025]). This does not meet a 5/6-style stability criterion, but the macro structural evidence remains positive.

## Q5 — Is pattern primarily family/domain context rather than battery identity?

**Not as a cross-family universal mechanism.** Within-family shuffling changes MAPE by only 0.0112 pp on average in absolute value, while cross-family shuffling is worse than Normal in 4/6 cells. It is consistently harmful for HUST (3/3) but not Stanford (1/3); the equal-family mean effect is only 0.0318 pp. Thus battery-identity coding remains unsupported, and a general family-specific context claim is also not confirmed. The defensible result is partial, domain-dependent context evidence.

| Family | Normal | Zero | Within-family shuffle | Cross-family shuffle |
|---|---|---|---|---|
| HUST | 7.8511 | 8.5287 | 7.8724 | 8.0606 |
| Stanford | 5.1852 | 5.2668 | 5.1856 | 5.0392 |

## Advantages and evidence strengths

- Split-specific LoRA, validation-only locking, immutable outer artifacts, and physical-battery-first hierarchical bootstrap directly address leakage and pseudo-replication.
- The selected HUST/Stanford pair probes both a favorable and a negative-transfer domain at low cost.
- Pattern interventions use 100 permutations per fold-seed cell and preserve state, features, SOH, targets, and parameters.

## Limitations and risks

- Only two outer families and three seeds are evaluated; the study cannot establish universality.
- Several mean conclusions are sensitive to seed3407/HUST, demonstrating optimization instability rather than a stable mechanism.
- Cross-family donor pools confound family identity with all family-level distribution differences; they localize contextual dependence but do not identify a causal semantic factor.
- Outer inference elapsed time could not be recovered after a post-processing-only retry; hashes and one-shot status are retained, but that runtime field is missing.

## Claim boundary and next action

Do not claim a universal degradation manifold, stable current-state-relative superiority, stable stage mechanism, or universal family-specific pattern mechanism. The required narrative is **EMPIRICAL-METHOD-ONLY**: stop mechanism expansion, retain the negative evidence, return to the locked candidate, and complete clean baselines plus the main empirical paper. MATR multi-seed is not recommended and was not run.
