# SAED0 Architecture Development Report

## Scope

本文件记录 SAED0 的输入审计与 M1 seed-2024 四折筛选。外层 Li LODO、Na-ion、Zn-ion 未访问。

实际父提交：`3ca5a965c016b5fde6c0e525add738be21d054d9`；运行模式：`formal M1 screen`。

## 1. Protocol and input audit

输入审计见 `audit/SAED0_INPUT_SEMANTICS_AUDIT.md` 和 `audit/SAED0_PROTOCOL_AUDIT.json`。规范曲线通道为 `[V,I,Q,normalized_coordinate]`；第四通道没有被解释为实测 SOC。所有输入仅使用 cycles 1–100，self reference 使用 cycles 1–5，global reference 仅由 source-train 构造；future SOH、EOL、future mask、target-domain statistics 未进入模型。

## 2. Architecture equations

A0 uses the locked T1 state-anchored path `SOH_K + D_0(H_abs,h)`. M1 adds `H_rel = E_rel(X_{1:K} - X_ref)` and fuses `H = H_abs + alpha_rel P(H_rel)`, with `alpha_rel(0)=0`. The global control has the same branch and parameter count, replacing the battery-specific first-five-cycle reference by a source-train-only global reference.

## 3. M1 seed-2024 four-fold screen

| Cell | mean dataset-macro MAPE (%) | vs A0 gain (pp) |
|---|---:|---:|
| A0_ANCHOR_BASE | 1.757861 | 0 |
| A1_SELF_REFERENCE | 1.710699 | 0.047162 |
| A1_GLOBAL_REFERENCE_CONTROL | 1.701714 | 0.056147 |

Self-reference 相对 A0 平均增益 `0.047162` pp，正向 `4/4`；相对 global control 增益 `-0.008985` pp，胜出 `2/4`。
M1 promotion gate：`FAIL`。失败原因是 self-reference 相对 global control 的预注册要求（至少 0.02 pp 且至少 3/4 折）未满足。

## 4. Controls, consistency, and risk

A0 是复用的 T1 A1 true-anchor 结果；A1 self/global 参数量相同，使用相同 AdamW、学习率、权重衰减、batch size、epoch、patience、梯度裁剪和 validation-selection 规则。每个新训练目录均包含 manifest、history、metrics、per-battery validation、source-domain risk、loader order hashes 和 validation predictions。source-domain risk 已汇总到 `results/saed0/source_domain_risk.csv`。

A1 self-reference 相对 A0 在四折都为正，但 global-reference control 更低，说明本轮增益不能归因于 battery-specific first-five reference；这不是 SAED0 假设通过的证据。

## 5. Blocked stages and diagnostics

由于 M1 gate 失败，按 stop rule 未执行 M1 多种子确认、M2 mechanism factorization、M3 transition operator、bootstrap、domain identifiability、transition probe、representation discrepancy 和机制热图。对应结果文件以 `NOT_RUN_M1_GATE_FAIL` 明确标记，避免把未执行分析误写成零结果。

参数量与运行时间记录在 `results/saed0/parameter_counts.csv` 和 `results/saed0/runtime.csv`；M2/M3 参数、运行时间、bootstrap CI 和 horizon diagnostics 不适用。

## 6. Cumulative ablation and claim boundary

| Variant | Self-reference evolution | Physics factorization | Dynamics operator | Anchor | MAPE |
|---|---|---|---|---|---:|
| A0 |  |  |  | ✓ | 1.757861 |
| A1 | ✓ |  |  | ✓ | 1.710699 |
| A2 | blocked | blocked |  | ✓ | — |
| A3 / SAED | blocked | blocked | blocked | ✓ | — |

本轮不能声称 SAED-Net，也不能声称 microscopic SEI/LLI/LAM 识别。可保留的结论是：在锁定的 T1 A0 协议下，M1 self-reference 在 seed 2024 四折相对 A0 改善，但没有击败同容量 global-reference control，因此 reference-relative electrochemical evolution 的 battery-specific specificity 未通过预注册筛选。

## 7. Final decision

`SAED_NOT_SUPPORTED`。没有执行 formal outer Li LODO 或 Na-ion/Zn-ion evaluation。
