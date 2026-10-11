# N31.0 State-Memory & Degradation-Dynamics Architecture Attribution Screen

## 1. Objective & novelty boundary

N31.0 在严格 source-internal nested holdout 上检验三个可归因假说：

1. **H-MEMORY**：xLSTM 是否比原 Transformer 和参数接近的 GRU 提供可外推的 history memory；
2. **H-COMPLEMENT**：Transformer+xLSTM 是否比 Transformer+matched local convolution 提供独立互补信息；
3. **H-DYNAMICS**：固定 RK4 的 latent Neural ODE residual 是否比普通 MLP residual 与 17-knot smooth residual 提供独立增益。

本轮不是 outer LODO 正式验收，也没有访问任何 outer target/test 标签。历史 N30 的 outer MAPE 只作背景，未用于本轮选择。

## 2. Environment & provenance

- Protocol: `N31_0_STATE_MEMORY_DYNAMICS_ARCHITECTURE_SCREEN_V1`
- Tasks: HUST→ISU_ILCC、ISU_ILCC→MATR、RWTH→Stanford_2、MATR→Tongji
- Input: `N1A-V4_SOH_RAW`, `[B,100,4,300]`, 128 fixed global queries, encoded SOH100 anchor
- Optimizer: AdamW, lr `3e-4`, weight decay `1e-4`, batch `32`, max `40` epochs, source-validation macro-MAPE selection
- Device: CUDA run on the existing Windows PyTorch environment; no checkpoint was retained
- Official xLSTM: native PyTorch mLSTM stack, version `2.0.6`, loaded from the ignored local dependency cache; package metadata is Apache-2.0. See the [NX-AI xLSTM repository](https://github.com/NX-AI/xlstm).
- Audit lock SHA256: `43d1967e8b3002021647272090f056399da0bdd0275107e65f16a4b8576a24b8`
- Runner SHA256: `08ff7178d6ff244df8fc64edc7909700f77a2f33b6e1a0d370bb15550e237ba3`

## 3. Protocol and leakage audit

The four outer domains were physically removed before dataset construction. Each task then removed its inner source holdout from training, normalization, and checkpoint selection. Inner holdout was evaluated once after source-validation selection. The independent audit returned **PASS**:

| Check | Result |
|---|---:|
| Completed screen fits | 32/32 |
| Outer target accessed | false |
| Test rows after pruning | 0 in every run |
| Train/val/inner ID overlap | none |
| Lock/runner hashes | matched |
| Checkpoint retained | false |
| Fixed RK4 NFE | 64 |
| ODE finite and nonzero gradients | pass |
| Smoke artifacts retained | false |

## 4. Architecture and structural matching

| Cell | Total params | Active-forward params | Role |
|---|---:|---:|---|
| C0_SADT | 807,652 | 690,784 | exact H0 Transformer + direct anchored head |
| M1_XLSTM | 824,836 | 707,968 | true 4-block official mLSTM replacement |
| M1C_GRU | 844,516 | 727,648 | 4-layer GRU capacity control |
| M2_TXLSTM | 1,371,397 | 1,254,529 | Transformer + zero-start mLSTM branch |
| M2C_TCONV | 1,348,677 | 1,231,809 | Transformer + zero-start local-conv control |
| D1_NODE | 816,070 | 699,202 | C0 + latent ODE residual, FP32 RK4, 16 steps |
| D2_MLP | 816,038 | 699,170 | C0 + pointwise MLP residual |
| D3_SMOOTH | 815,846 | 698,978 | C0 + 17-knot smooth residual |

M1/M1C remove the unused Transformer history blocks before wrapping, so the replacement is not an inactive-parameter capacity trick. M2 alpha and all D residual scales are initialized at zero; D1/D2/D3 nevertheless receive nonzero gradients during training.

## 5. S1 screening results

Inner source-holdout macro-MAPE is averaged equally over the four tasks; it is a development screen, not an untouched outer-test estimate.

| Cell | Inner MAPE (%) | Gain vs C0 (pp) |
|---|---:|---:|
| C0_SADT | 3.195469 | 0 |
| M1_XLSTM | 3.084888 | +0.110581 |
| M1C_GRU | 2.985737 | +0.209731 |
| M2_TXLSTM | 3.031868 | +0.163601 |
| M2C_TCONV | 3.195432 | +0.000036 |
| D1_NODE | 3.010105 | +0.185364 |
| D2_MLP | 3.188660 | +0.006809 |
| D3_SMOOTH | 2.924258 | +0.271211 |

### 5.1 Pre-registered gates

- **M1 xLSTM vs C0**: +0.1106 pp mean, but only 1/4 positive tasks; **FAIL**.
- **M1 xLSTM vs GRU**: −0.0992 pp mean and 2/4 positive tasks; **FAIL**.
- **M2 Transformer+xLSTM vs C0**: +0.1636 pp mean, 2/4 positive tasks; **FAIL**.
- **M2 Transformer+xLSTM vs matched local conv**: +0.1636 pp mean, 2/4 positive tasks; **FAIL**.
- **D1 ODE vs C0**: +0.1854 pp mean and 4/4 positive tasks; **PASS for this single comparison**.
- **D1 ODE vs D2 MLP**: +0.1786 pp mean and 4/4 positive tasks; **PASS for this single comparison**.
- **D1 ODE vs D3 smooth**: −0.0858 pp mean, only 2/4 positive tasks, worst task −0.3553 pp; **FAIL**.

The hypothesis gate requires every necessary control to pass. Therefore the automated decision is:

> **NO_GO — no N31.0 hypothesis is promoted to S2.**

## 6. Mechanism attribution and failure analysis

### History memory

xLSTM did not provide a stable mechanism gain. It improved RWTH→Stanford_2 by `+0.5901 pp` relative to C0, but was negative on the other three tasks. The GRU control was better overall than xLSTM (`2.985737%` vs `3.084888%`), so the screen does not support an xLSTM-specific memory claim. Transformer+xLSTM had almost exactly the same result as the matched local-conv control; this rejects a robust complementarity claim under this protocol.

### Future dynamics

The ODE residual improved every task relative to C0 and D2, but lost to the smooth 17-knot residual. The strongest observed signal is therefore **a low-dimensional smooth correction**, not evidence that continuous latent ODE evolution is necessary. D1's fixed solver cost is also materially higher than D2/D3 (64 vector-field evaluations per forward).

### Horizon diagnostic

The new `tau400` audit is stored with valid support counts. For example, C0 inner-holdout tau400 errors were 4.9630%, 2.6719%, 1.4981% (one valid Tongji battery), and 8.9314% across the four tasks; D1 gave 4.9753%, 2.6618%, 1.3680%, and 8.8482%. The long-horizon pattern is domain dependent and does not rescue the failed architecture gates.

## 7. Decision

`N31_0_DECISION.json` is **NO_GO** and `N31_0_AUDIT.json` is **PASS**. S2 seeds 42 and 3407 were correctly not run. The result is a valid negative architecture screen, not a failed engineering run.

## 8. Next experiment (not executed)

Do not combine M2 and D1. The only defensible follow-up would be a separately locked, minimal **smooth anchored residual attribution** experiment, because D3 was the best control. That experiment must compare the 17-knot correction against a parameter-matched direct-head control and then be tested on the untouched outer LODO protocol. No claim that D3 is a final model is made here.

## 9. Artifact index

- Lock: `configs/N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json`
- Model: `src/models/n31_state_memory_dynamics/model.py`
- Runner: `scripts/run_n31_0_architecture_attribution.py`
- Independent audit: `scripts/audit_n31_0_architecture_attribution.py`
- Results: `results/n31_0_architecture_attribution/`
- Decision: `results/n31_0_architecture_attribution/N31_0_DECISION.json`
- Audit: `results/n31_0_architecture_attribution/N31_0_AUDIT.json`

