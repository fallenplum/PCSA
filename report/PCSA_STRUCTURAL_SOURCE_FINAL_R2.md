# PCSA Structural Source R2 — 36-cell mechanism report

## Scope and claim boundary

本报告汇总 R0–R4 的可审计结果，重点覆盖已完成的 36-cell `NoExplicitODS-Ref` development screening：

- folds：`CALCE`, `MICH`
- seeds：`42`, `2024`, `3407`
- variants：`S+D`, `S+A`, `M+D`, `M+A`, `Dual-TrueAnchor`, `Dual-TrainMeanAnchor`
- selection：validation `context_100_mape_percent`（K=100）
- outer test：**sealed**，本阶段未读取 test labels 或 test metrics

R5 latent-delta matched-information audit 尚未执行。因此本报告是 **R4 complete / structural-source screening complete**，不是完整 R2 protocol 的 architecture lock，也不构成论文正式机制结论。

## Gate summary

| Gate | Status | Evidence | Claim boundary |
|---|---|---|---|
| R0 F8/F9 duplicate-config forensic | `DUPLICATE_CONFIG_NOT_ACTUALLY_IDENTICAL` at provenance layer | `audit/PCSA_F8_F9_DUPLICATE_CONFIG_FORENSIC_R2.md` | 历史 gap 不能仅按单次排序解释 |
| R1 exact repeat | `FAIL_REPRODUCIBILITY` | 5 repeats, range `0.0625164368 pp` | 暴露首个 optimizer step 后 CUDA/AMP 分叉 |
| R2 strict deterministic mode | `PASS_STRICT` | 3 repeats, range `0 pp`, all fingerprints equal | 当前硬件/源码模式可严格复现 |
| R3 NoExplicitODS reference | `PASS` | state invariance/no-gradient/unit audit | 结构 reference 干净；不是增益证明 |
| R4 Stage×Decoder + matched anchor | `COMPLETE` | 36/36 cells, 0 failures | development-only structural evidence |
| R5 matched latent deltas | `NOT_EXECUTED` | no `results/pcsa_latent_delta_matched_r2/` | latent delta source remains unresolved |

## R4 aggregate validation results

Numbers below are validation K100 MAPE in percent; lower is better. Means and SD are across the six fold×seed cells for each variant.

| Variant | Mean | SD | Parameter note |
|---|---:|---:|---|
| `S+D` | 2.028930 | 0.114511 | full DualCoordinate |
| `M+D` | 2.085151 | 0.086599 | full DualCoordinate |
| `S+A` | 12.352515 | 0.230022 | absolute-only; not parameter-matched |
| `M+A` | 12.368248 | 0.265840 | absolute-only; not parameter-matched |
| `Dual-TrueAnchor` | 2.028930 | 0.114511 | same full head as `S+D` |
| `Dual-TrainMeanAnchor` | 2.341876 | 0.063807 | same full head; train-only mean anchor |

The complete per-cell values are in `results/pcsa_stage_decoder_r2/per_cell_k100.csv`; the machine-readable analysis is `results/pcsa_stage_decoder_r2/R4_ANALYSIS.json`.

## Mechanism comparisons

### Stage aggregation

The prompt defines positive stage effect as `M+D-S+D` or `M+A-S+A`.

- `M+D-S+D`: mean **+0.056222 pp**, positive in **4/6** fold×seed cells.
- `M+A-S+A`: mean **+0.015733 pp**, positive in **2/6** fold×seed cells.

The signs are mixed across seeds and folds. The DualCoordinate comparison has a small positive mean, while the absolute-only comparison is near zero and directionally unstable. **StagePyramid is therefore `INCONCLUSIVE` as a stable independent mechanism source.**

### DualCoordinate versus absolute-only

Absolute-only validation error is around 12.35%, whereas full DualCoordinate is around 2.03%. This is a large structural separation, but the prompt explicitly says the absolute-only residual/gate branch is not parameter-matched. It cannot identify a clean capacity-independent DualCoordinate causal gain. **Classification: `INCONCLUSIVE` for a parameter-matched decoder mechanism claim.**

### Current-SOH anchor matched control

`Dual-TrueAnchor` and `Dual-TrainMeanAnchor` use the same full DualCoordinate head and identical parameter counts (`1,411,015` total; `1,274,115` trainable). Only current-battery anchor information changes.

- `TrainMeanAnchor-TrueAnchor`: mean **+0.312946 pp**
- positive in **6/6** fold×seed cells
- CALCE mean: **+0.353926 pp**
- MICH mean: **+0.271966 pp**

Because a positive value means the train-mean anchor has higher error, this is **`SUPPORTED BUT NOT FINAL` evidence that current-SOH anchor information contains battery-specific trajectory-coordinate information**. It is not yet a 10-fold or outer-test mechanism confirmation.

## Reproducibility and numerical implementation

The original R1 exact repeats failed the engineering gate: initialization, sampler, batches and first forward matched, but parameters diverged after the first optimizer step and K100 range was `0.0625164368 pp`.

R2 strict mode passed three independent repeats with identical fingerprints and K100 MAPE `1.9715701451%` in all three runs. PyTorch 2.4.1+cu121 reported no deterministic CUDA implementation for `upsample_linear1d_backward_out_cuda`; the affected align-corners=True interpolation was replaced by an explicit cached fixed-weight matrix multiplication. The unsupported-op stack and AMP-off diagnostic failures remain preserved. This fallback is part of the locked execution mode and is not silent.

## Answers to the source questions

1. The historical F8/F9 duplicate gap cannot be attributed to a verified configuration difference: normalized execution parameters were not sufficient to explain it, but historical provenance/runtime records were incomplete. The same-source R1 repeat failure shows that training nondeterminism is a real contributor; it does not prove it is the sole historical cause.
2. The current strict execution mode reproduces exactly on the recorded RTX 4060 / PyTorch 2.4.1+cu121 environment.
3. Observed pre-fix repeat range was `0.0625164368 pp`; observed strict range was `0 pp` across three repeats.
4. NoExplicitODS passed the structural audit.
5. StagePyramid has a small mixed-sign signal, not a stable cross-fold mechanism.
6. DualCoordinate versus absolute-only is not parameter-matched; its structural separation cannot be treated as a clean causal decoder gain.
7. The matched current-SOH anchor control supports battery-specific anchor information, but only on two development folds.
8. Cumulative latent-delta value is unresolved.
9. Local latent-delta value is unresolved.
10. Delta interaction is unresolved.
11. The old F9 width-varying ranking is not a clean information result and remains `HYPOTHESIS_ONLY`.
12. The anchor effect is larger than the historical pre-fix repeat range, but the comparison crosses execution modes; no formal effect/noise claim is made.
13. The strongest current candidate source is current-SOH anchor information; it is `SUPPORTED BUT NOT FINAL`.
14. There is not enough evidence for a unified new network-centric principle.
15. The key missing evidence is R5 matched latent-delta controls followed by the prompt’s R6 development expansion gate.

## Final classification

- **CONFIRMED:** R2 strict reproducibility gate; R3 NoExplicitODS structural reference; R4 36-cell completion and audit artifacts.
- **SUPPORTED BUT NOT FINAL:** battery-specific current-SOH anchor information in the matched control.
- **INCONCLUSIVE:** stable StagePyramid mechanism; parameter-matched DualCoordinate mechanism.
- **REFUTED:** none of the mechanism hypotheses is formally refuted by this 2-fold screen.
- **HYPOTHESIS_ONLY:** historical F8/F9 rankings and any latent-delta interpretation before R5.

No `PCSA_STRUCTURAL_CANDIDATE_LOCK_R2.json` is generated because R5 and R6/R7 prerequisites remain incomplete.
