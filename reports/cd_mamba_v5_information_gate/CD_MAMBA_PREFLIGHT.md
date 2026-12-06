# CD-Mamba V5 Phase B Preflight 验证报告 (`CD_MAMBA_PREFLIGHT`)

- **执行设备**：`NVIDIA GeForce RTX 4060 Laptop GPU` | `FP32` | `tf32_allowed=False` | **`target_reads = 0`**
- **参数锁定校验**：`Static-Align-Abs / ETC / CTE` 参数严格一致（`103933`）；详见 [CD_MAMBA_PARAMETER_AUDIT.csv](CD_MAMBA_PARAMETER_AUDIT.csv)。

## 1. 结构不变性与安全性校验
- **零差分不变性（`x_obs == x_ref`）**：`Static-Align-ETC` max|d| = `0.00e+00`；`Static-Align-CTE` max|d| = `0.00e+00`（PASS `< 1e-6`）。
- **Anchor 通路物理隔离（变异 `x_obs` 后 max|delta_anchor|）**：`Abs` = `0.0e+00`, `ETC` = `0.0e+00`, `CTE` = `0.0e+00`（严格零泄漏），同时 Change 响应敏感度均 `> 1e-3`。
- **掩码外 `NaN` 安全性（禁止 `0*NaN`）**：全 3 组 Align 模型前向/反向传播零 `NaN`（PASS）。
- **`cutoff=40` 因果隔离性（篡改 `k >= 40` 后 max|delta_queries|）**：4 组模型均严格为 `0.00e+00`（PASS）。

## 2. 20 步源域训练冒烟测试（`MATR train`, `microbatch=16`）

| Arm | Step 1 Loss | Step 20 Loss | Min Loss | 20-step Sec | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| `Clean-Base` | 1.46786 | 0.39821 | 0.28101 | 2.21s | 619.0 |
| `Static-Align-Abs` | 1.46787 | 0.39821 | 0.28103 | 2.27s | 619.4 |
| `Static-Align-ETC` | 1.46786 | 0.39821 | 0.28102 | 2.16s | 619.6 |
| `Static-Align-CTE` | 1.46786 | 0.39821 | 0.28102 | 2.33s | 619.6 |

**Preflight 结论**：`PASS_ALL_INVARIANTS_AND_SMOKE_TESTS` — 允许启动 24 单元源域正式训练。
