# PCSA Universality Audit Report

## Executive decision

- Lineage gate: **LINEAGE-DIFFERENT-EXPLAINED**.
- Raw head-only ID pattern: **PCSA-ID-MIXED**.
- Raw head-only universality pattern: **PCSA-UNIVERSALITY-CONDITIONAL**.
- Formal inference status: **INVALID — REPRESENTATION_LEVEL_TEST_LEAKAGE_REUSED_LORA_SPLIT_MISMATCH**.

The three requested gate labels above describe the completed numerical matrix only. They are **not confirmatory PCSA universality claims**, because the reused Battery-LoRA representation was trained on an older split that overlaps current test/held-out batteries. The only valid conclusion is that the experiment must be rerun with split-specific/fold-specific source-only LoRA.

## Stage completion and validity

| Stage | Execution | Validity |
|---|---|---|
| 0 lineage | complete | valid, with explicitly retained UNKNOWN/MISSING fields |
| 1 pooled ID, 3 seeds | complete | invalid for formal test inference due reused-LoRA split mismatch |
| 2 runtime pilot | complete | cost measurement partial; feature/LoRA prep and peak memory were not instrumented |
| 3 12-family LOFO, seed 2024 | complete after one-time continuation | invalid as OOD because held-out batteries affected reused LoRA |
| 4 selected 6 families x 3 seeds | complete, 36 model runs | invalid as OOD confirmation for the same reason |

## 1–3. Lineage reconciliation

The old mainline 4.757% PCSA and strict-A1 6.234% run use the same core 1,483,171-parameter PCSA head architecture, but they are not the same complete experiment definition. Their feature archives, selection metric/split lineage, seeds/retraining and checkpoint hashes differ. The canonical architecture is the old standalone mainline PCSA head (`stage_conditioned_pattern`, `dual_coordinate`, hidden 128, 2 temporal layers, 128 anchors, last-SOH baseline); GRU residual adapters remain excluded. A0-PM has 1,520,777 parameters versus 1,483,171, a 2.536% difference, so the <=5% parameter-matching gate passes.

## 4–5. Dataset inventory

The actual corpus contains **12 reliable filename-prefix families** and no independent dataset metadata field; therefore Stage 3 is Leave-One-Family-Out, not a proven dataset-level LODO. Total batteries: 576. Valid K=100 counts:

| Family | Batteries | Valid K=100 |
|---|---:|---:|
| CALCE | 5 | 5 |
| HUST | 44 | 44 |
| ISU-ILCC | 142 | 141 |
| MATR | 103 | 103 |
| MICH | 30 | 29 |
| RWTH | 48 | 48 |
| SNL | 32 | 31 |
| Stanford | 101 | 101 |
| Tongji1 | 28 | 27 |
| Tongji2 | 38 | 37 |
| Tongji3 | 3 | 3 |
| UL-PUR | 2 | 1 |

## 6–8. Pooled seen-family results (descriptive, contaminated)

- Mean battery-macro MAPE: A0-PM 1.8361% vs PCSA 1.6438%.
- Mean dataset/family-macro MAPE: A0-PM 1.7339% vs PCSA 1.6163%.
- Mean micro MAPE: A0-PM 2.1869% vs PCSA 2.1125%.
- Positive ID families: 8/11 (72.7%); positive family-seed pairs: 25/33 (75.8%).
- The 75% positive-family threshold is missed, so the raw gate is `PCSA-ID-MIXED`. UL-PUR has no legal pooled test item and is excluded from the 11 evaluable ID families.

| Family | A0-PM | PCSA | Gain | 95% battery bootstrap CI | Positive seeds |
|---|---:|---:|---:|---:|---:|
| CALCE | 2.8655 | 3.0972 | -0.2317 | [-0.4794, +0.0161] | 1/3 |
| HUST | 2.8923 | 2.9688 | -0.0764 | [-0.7031, +0.4857] | 2/3 |
| ISU-ILCC | 2.4302 | 2.2764 | +0.1538 | [-0.2709, +0.6020] | 3/3 |
| MATR | 1.4127 | 1.3850 | +0.0277 | [-0.1616, +0.2240] | 2/3 |
| MICH | 1.0617 | 1.1620 | -0.1004 | [-0.2688, +0.0721] | 2/3 |
| RWTH | 0.9165 | 0.9067 | +0.0098 | [-0.0935, +0.1182] | 2/3 |
| SNL | 1.7568 | 1.2157 | +0.5411 | [+0.1678, +0.9354] | 3/3 |
| Stanford | 2.1360 | 1.6158 | +0.5202 | [+0.3582, +0.6846] | 3/3 |
| Tongji1 | 1.5981 | 1.1805 | +0.4175 | [-0.1042, +1.0044] | 2/3 |
| Tongji2 | 0.7028 | 0.5542 | +0.1486 | [-0.0294, +0.3619] | 3/3 |
| Tongji3 | 0.8617 | 0.6324 | +0.2293 | [-0.1477, +0.5907] | 2/3 |


ID-negative families are CALCE, HUST and MICH. SNL and Stanford show the clearest positive ID battery-bootstrap intervals. These signs are descriptive only because the representation-level test split is contaminated.

## 9–10. Runtime and cost gate

The pilot estimated the 12-family Stage 3 at **14,282.9 s = 3.97 h**, versus **10,719.0 s = 2.98 h** for the historical 27-run reference. The original automatic decision was **COST-GATE-STOP**. Stage 3/4 were nevertheless completed under the subsequent explicit continuation request; no seeds or folds were silently removed. Feature-preparation time, LoRA-preparation time and peak GPU memory remain unmeasured, so the cost accounting is incomplete.

## 11–14. Raw LOFO spectrum and ID–OOD matrix

Raw positive OOD families: 8/12. The raw type counts are N/A-ID=1, Type-I=6, Type-II=2, Type-III=2, Type-IV=1. UL-PUR is `N/A-ID` because it lacks a legal pooled ID test item.

| Held-out family | N | A0-PM | PCSA | Raw OOD gain | Raw type |
|---|---:|---:|---:|---:|---|
| MATR | 103 | 8.6945 | 2.3684 | +6.3261 | Type-I |
| SNL | 32 | 7.0852 | 2.9437 | +4.1415 | Type-I |
| HUST | 44 | 14.4865 | 11.8541 | +2.6324 | Type-IV |
| ISU-ILCC | 142 | 8.1056 | 5.6133 | +2.4923 | Type-I |
| UL-PUR | 2 | 3.7254 | 1.9046 | +1.8208 | N/A-ID |
| Tongji2 | 38 | 1.0227 | 0.6986 | +0.3241 | Type-I |
| Tongji1 | 28 | 1.7168 | 1.5710 | +0.1457 | Type-I |
| RWTH | 48 | 4.7861 | 4.6431 | +0.1429 | Type-I |
| CALCE | 5 | 3.1471 | 3.1945 | -0.0473 | Type-III |
| Tongji3 | 3 | 1.3016 | 1.7387 | -0.4371 | Type-II |
| Stanford | 101 | 4.7497 | 5.5309 | -0.7812 | Type-II |
| MICH | 30 | 2.8741 | 3.7384 | -0.8643 | Type-III |


Stanford is raw Type-II: its ID gain is positive while all three selected LOFO seeds are negative. Under an otherwise valid representation this would indicate unseen-transfer mismatch, not intrinsic PCSA incompatibility. Here that mechanism conclusion remains provisional because Stanford batteries were not excluded from the reused LoRA training lineage. No reliable matched support-distance artifact was found, so Spearman rho, permutation uncertainty and the distance trend are **N/A**, not zero.

## 15. Selected three-seed confirmation (descriptive, contaminated)

Screening mean direction is reproduced in 5/6 selected families.

| Family | A0-PM mean±std | PCSA mean±std | Gain mean±std | Positive seeds | 95% battery bootstrap CI |
|---|---:|---:|---:|---:|---:|
| MATR | 7.9700±0.7485 | 3.0919±0.7401 | +4.8781±0.1223 | 3/3 | [+3.7293, +4.5407] |
| SNL | 5.7298±0.7970 | 3.7168±0.6584 | +2.0130±1.2862 | 3/3 | [+0.7443, +1.7880] |
| Stanford | 4.6387±0.8764 | 6.1042±0.5585 | -1.4655±0.7645 | 0/3 | [-1.5364, -1.3254] |
| MICH | 4.1362±0.8034 | 4.2502±0.3108 | -0.1140±0.6161 | 1/3 | [-0.2115, +0.1311] |
| CALCE | 3.3254±0.3583 | 3.2700±0.3580 | +0.0553±0.1289 | 2/3 | [-1.9416, +1.1348] |
| ISU-ILCC | 7.1504±0.5788 | 5.6421±0.1016 | +1.5083±0.6584 | 3/3 | [+0.2939, +0.9275] |


MATR, SNL, Stanford and ISU-ILCC are directionally unanimous across seeds. MICH retains a slightly negative mean but only 2/3 seeds are non-positive; CALCE flips from a small negative screening gain to a small positive three-seed mean. This is why the raw pattern is conditional rather than strong.

## 16–18. Final interpretation and unique next route

Raw head-level results look **support-dependent / conditional**, not broadly universal: PCSA is strongly positive on MATR/SNL/ISU-ILCC, robustly negative on Stanford, and unstable or weak on CALCE/MICH. However, the current evidence is **not sufficient to enter Support-Aware PCSA**, because the reused LoRA invalidates both formal ID and OOD attribution. It also does not justify PCSA redesign: the failure is first a protocol/upstream representation-split problem.

### Unique recommended route

**Rebuild Battery-LoRA and Moirai feature archives separately for each locked pooled seed and every LOFO fold using source-train batteries only, then rerun A0-PM vs canonical PCSA with the same head protocol.** Only after this leakage-safe rerun may the Type-II/III matrix decide between Support-Aware routing and PCSA redesign.

## Required labels

```text
LINEAGE-DIFFERENT-EXPLAINED
PCSA-ID-MIXED                 # raw descriptive label; formal inference invalid
PCSA-UNIVERSALITY-CONDITIONAL # raw descriptive label; formal inference invalid
```

## Advantages and risks

Advantages: the complete head-training matrix, parameter matching, physical-battery split integrity, 10,000-repeat battery bootstraps and multiseed direction checks are now auditable. Risks: the representation leakage is upstream of both heads, so paired gains may still be useful diagnostically but cannot be reported as unbiased ID/OOD generalization; small families such as CALCE, Tongji3 and UL-PUR also have intrinsically weak statistical resolution.

Confidence: **high** for completion, parameter matching, split overlap and the invalidity diagnosis; **medium** for descriptive gain directions; **low/not estimable** for formal PCSA universality until the leakage-safe rerun.
