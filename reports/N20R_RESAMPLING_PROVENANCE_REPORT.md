# N20R — Raw-to-Canonical Resampling Provenance

## Controlled read-only comparison

All five N20 below-gate cases and one passing CALCE control are source-train.
Raw content hashes, first100 cycles, nominal capacity, protocol SOC interval,
cleaning and loader are identical. Only its two existing resampling branches
change. No future labels, validation outcomes or forecasting models are used.

| Battery | SOC-branch equality (%) | Capacity-branch equality (%) |
|---|---:|---:|
| CALCE_CS2_33.pkl | 99.9967 | 100.0000 |
| MATR_b4c7.pkl | 99.6778 | 100.0000 |
| SNL_18650_LFP_25C_0-100_0.5-3C_a.pkl | 75.2444 | 100.0000 |
| Tongji1_CY35-05_1--1.pkl | 99.8511 | 100.0000 |
| Tongji2_CY25-05_1--8.pkl | 99.8489 | 100.0000 |
| Tongji3_CY25-05_2--3.pkl | 99.8233 | 100.0000 |

Capacity alignment reproduces every sampled canonical V/I/Q tensor exactly.
SOC alignment fails the 99.9% threshold in five cases, including 75.2444%
equality for the inspected SNL LFP cell. The mismatch is therefore explained
by the resampling branch in these samples, rather than archival precision.
This is six-cell evidence, not proof for all 576 batteries.

## Engineering finding and repair

The legacy `_get_cache_key` returns the same key for BatteryMFormer
(SOC resampling) and CPTransformer (capacity resampling):

`Li_ion_2021_train_current_voltage_100_300_1_5000_capresampleTrue_v3_soc_alignchk1`

That collision permits cross-branch cache reuse. It does not establish which
historical process created each cache. Existing canonical inputs and results
are unchanged; replacing them would change the input protocol.

New builders have an explicit prefix-only reconstruction adapter. Its identity
includes alignment branch, loader and adapter hashes, raw content SHA-256,
battery ID, K=100 and curve length. The two branches now yield distinct
identities. It calls preprocessing directly and never accepts legacy cache
fallbacks. Future builders must additionally establish corpus-wide raw-to-cache
reconstruction before treating a new field as protocol preserving.

The fourth coordinate in the canonical N-series corpus is synthetic 0–1
across the concatenated charge/discharge curve. It is not measured SOC.
The loader's fourth channel is derived from supplied protocol SOC limits and
cumulative capacity; it is also not directly measured SOC. Any later audit
must name these quantities accurately and cannot claim microscopic mechanism
identification from them.

## Decision and evidence boundary

**CAPACITY_BRANCH_EXPLAINS_SAMPLED_CACHE_WITH_KEY_COLLISION**. The numerical follow-up gate in N20 remains failed.
No precision-specific network is promoted. A separately locked SOC-coordinate
input attribution may examine a different question; it must not be presented
as a repair of old forecasting scores or evidence of a new architecture.

Advantage: makes the input branch reproducible and prevents silent cache
substitution. Risk: sample coverage is finite, protocol SOC values are inferred,
and this comparison measures reconstruction, not predictive information.
Confidence is high in the demonstrated key collision and six-cell matching;
causal claims about forecasting error remain unsupported.
