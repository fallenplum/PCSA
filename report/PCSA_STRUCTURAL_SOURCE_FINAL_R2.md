# PCSA Structural Source R2 — R0–R6 mechanism report

## Scope and claim boundary

本报告汇总 R0–R6 的可审计结果，覆盖 36-cell `NoExplicitODS-Ref` structural screening 和 24-cell latent-delta matched-information audit：

- folds：`CALCE`, `MICH`
- seeds：`42`, `2024`, `3407`
- variants：`S+D`, `S+A`, `M+D`, `M+A`, `Dual-TrueAnchor`, `Dual-TrainMeanAnchor`
- selection：validation `context_100_mape_percent`（K=100）
- outer test：**sealed**，本阶段未读取 test labels 或 test metrics

R5 已完成，但其 primary latent-delta effects 未通过 R6 正方向门槛；R6 Gate A、Gate B 和 R7 architecture lock 均未执行。因此本报告不是 architecture lock，也不构成论文正式机制结论。

## Gate summary

| Gate | Status | Evidence | Claim boundary |
|---|---|---|---|
| R0 F8/F9 duplicate-config forensic | `DUPLICATE_CONFIG_NOT_ACTUALLY_IDENTICAL` at provenance layer | `audit/PCSA_F8_F9_DUPLICATE_CONFIG_FORENSIC_R2.md` | 历史 gap 不能仅按单次排序解释 |
| R1 exact repeat | `FAIL_REPRODUCIBILITY` | 5 repeats, range `0.0625164368 pp` | 暴露首个 optimizer step 后 CUDA/AMP 分叉 |
| R2 strict deterministic mode | `PASS_STRICT` | 3 repeats, range `0 pp`, all fingerprints equal | 当前硬件/源码模式可严格复现 |
| R3 NoExplicitODS reference | `PASS` | state invariance/no-gradient/unit audit | 结构 reference 干净；不是增益证明 |
| R4 Stage×Decoder + matched anchor | `COMPLETE` | 36/36 cells, 0 failures | development-only structural evidence |
| R5 matched latent deltas | `COMPLETE` | 24/24 cells; identical 1,411,015 total / 1,274,115 trainable parameters; 384-delta input; outer test sealed | primary cumulative/local effects are negative on the two development folds |
| R6 screening → expansion gate | `BLOCKED_UNTIL_R5_EFFECT_GATE` | `results/pcsa_latent_delta_expansion_r6/R6_GATE_A_DECISION.json` | no primary comparison has positive macro mean and 2/3 positive seeds on both folds |
| R7 architecture lock | `NOT_EXECUTED` | R6 gate failed; no candidate-lock file generated | no architecture claim is permitted |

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

### Matched latent-delta controls (R5)

R5 固定 `latent_delta_mode=both`，四个变体均使用 384 维 delta projection 输入，参数量和 LayerNorm 宽度一致；`train_mean` profile 只由 source-train batteries 按 prefix context 计算。所有 24 个 CALCE/MICH × 4 variant × 3 seed 单元成功完成，outer test 保持 sealed。

| Primary comparison | Mean effect (pp) | SD (pp) | Positive cells |
|---|---:|---:|---:|
| cumulative at local=true (`D01-D11`) | −0.111175 | 0.096533 | 1/6 |
| cumulative at local=mean (`D00-D10`) | −0.099885 | 0.057261 | 0/6 |
| local at cumulative=true (`D10-D11`) | −0.050439 | 0.064931 | 1/6 |
| local at cumulative=mean (`D00-D01`) | −0.039148 | 0.075190 | 2/6 |

正值才表示真实 battery-specific delta 有益。四个 primary comparison 均未达到正均值和每个 fold 至少 2/3 seed 同方向的 R6 Gate A 条件；因此当前两折 development evidence **不支持 latent cumulative/local delta 是独立增益来源**。interaction 的均值为 **+0.011290 pp**（4/6 正值，SD 0.076886 pp），但主效应没有通过门槛，interaction 仍只能标记为 `INCONCLUSIVE`，不能据此建立机制结论。

R6 runner 已写出 `R6_GATE_A_DECISION.json` 和 `R6_STATUS.json`；由于 R5 gate 失败，没有启动 10-fold Gate A，更没有启动 Gate B 或 R7。这个停止是协议规定的失败闭环，不是训练中断。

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
8. In the matched R5 audit, cumulative latent-delta replacement effects were negative on average in both controls (`−0.111175`, `−0.099885` pp); battery-specific cumulative delta is not supported as a positive source in this development audit.
9. In the matched R5 audit, local latent-delta replacement effects were also negative on average (`−0.050439`, `−0.039148` pp); battery-specific local delta is not supported as a positive source in this development audit.
10. The delta interaction is small relative to its cross-cell spread and lacks a supported primary effect; it remains unresolved/inconclusive.
11. The old F9 width-varying ranking is not a clean information result and remains `HYPOTHESIS_ONLY`.
12. The anchor effect is larger than the historical pre-fix repeat range, but the comparison crosses execution modes; no formal effect/noise claim is made.
13. The strongest current candidate source is current-SOH anchor information; it is `SUPPORTED BUT NOT FINAL`.
14. There is not enough evidence for a unified new network-centric principle.
15. The key remaining evidence is a different, prompt-authorized mechanism hypothesis after the R5 negative gate; the current protocol does not permit silently expanding R6 or locking an architecture.

## Final classification

- **CONFIRMED:** R2 strict reproducibility gate; R3 NoExplicitODS structural reference; R4 36-cell completion; R5 24-cell completion and audit artifacts.
- **SUPPORTED BUT NOT FINAL:** battery-specific current-SOH anchor information in the matched control.
- **INCONCLUSIVE / UNSUPPORTED IN THIS AUDIT:** stable StagePyramid mechanism; parameter-matched DualCoordinate mechanism; positive cumulative/local latent-delta information; delta interaction.
- **REFUTED:** none of the mechanism hypotheses is formally refuted as a universal statement; R5 does directionally contradict a positive latent-delta gain on these two development folds.
- **HYPOTHESIS_ONLY:** historical F8/F9 rankings and any latent-delta interpretation before R5.

No `PCSA_STRUCTURAL_CANDIDATE_LOCK_R2.json` is generated because the R6 effect gate failed and R7 prerequisites are not met.
