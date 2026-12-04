# OC-Mamba V3 (Observation-Constrained Mamba) 架构与对称控制规范

- 规范版本：`oc_mamba_v3_mechanism_validation_v1`
- 目的：在完整冻结历史 `Route-10` 绝对健康估计（Anchor）通路的前提下，通过严格单变量受控对照 `V3-A2` vs `V3-A1`，独立检验“物理观测坐标与选择性创新修正约束”的因果机制价值。

---

## 1. 三臂实验设计总览

| 实验臂 | Anchor 通路 | Change 分支 | 新增训练单元 | 可训练参数量 | 冻结参数量 |
|---|---|---|---:|---:|---:|
| `V3-A0` | 历史 `Route-10` (`a1` 终输出 / `a0` Change 条件) | 历史 `Route-10` (`H0` 跨圈 SSM + `FutureReadoutHead`) | 0（复用） | 0 | 101,459 |
| `V3-A1` | **完整冻结 `Route-10`**（`eval()`，`requires_grad=False`，输出 `a1` 与 `a0`） | 匹配控制：同骨架、输入驱动选择性写入 `u_Q,k` | 4 | **25,780** | **101,459** |
| `V3-A2` | **完整冻结 `Route-10`**（同上，`Anchor_A1 == Anchor_A2 == Anchor_A0`） | 验证机制：固定观测坐标 `C_Q=[1,0,...,0]` 与容量创新 `e_Q,k` | 4 | **25,780** | **101,459** |

---

## 2. 硬约束一：历史 Anchor 通路全链冻结

对每个 `fold × seed`，加载经 SHA256 验证的 P1-B1 `Route-10` checkpoint（`.cache/eo_ddssm_p1b/p1b1_fits/{fold}__Route-10__{seed}/selected.pt`）作为 `self.frozen_anchor_model`：
1. 完整冻结五维 Fick 观测器、圈内点编码器、`record_proj`、原 2 层 64 维 `CrossRecordSSM`、`FutureReadoutHead`（含 `anchor_mlp` 与 `query_mlp`）。
2. 全程固定为 `.eval()`（在 `model.train()` 重载中显式保持 `frozen_anchor_model.eval()`），全部 `101,459` 个参数设置 `requires_grad_(False)` 并从 `AdamW` 参数组彻底排除。
3. 前向在 `torch.no_grad()` 下计算 `tokens_h0`、`record_valid`、`a0`（无反馈 H0 锚点标量）、`a1`（有反馈 H1 锚点标量）。
4. **最终输出与内生条件**：
   - `anchor = a1`（冻结）
   - `H_hat(t) = a1 + (F_theta(S_x, a0, t) - F_theta(S_x, a0, 0))`（Change Head 内生条件严格为冻结 `a0`）
   - 严禁微调 Anchor、严禁新 Anchor Head、严禁自主 ODE / `r_b` / `a, D_c` / 强单调约束。

---

## 3. 硬约束二：A1 / A2 严格信息与参数对称

### 3.1 共同合法输入集合（K = 40/60/80/100 严格前缀切片）
1. **早 20 圈参考中心化的冻结 `H0` 记录特征 `tokens_h0_centered`（64 维）**：
   - 在切片 `0..K-1` 内取前 `0..min(20, K)-1` 条合法记录的 `tokens_h0` 均值（若前 20 圈无合法记录则退回 `0` 均值），所有合法记录减去该个体早期均值，无效记录恒置 `0`。
   - **明确风险披露**：减去前 20 圈参考均值可抑制静态域截距直接泄漏并突出圈间演化，但也**可能损失一部分编码真实初始工况/电流倍率/极化背景的静态信号**；此操作在 `V3-A1` 与 `V3-A2` 中完全一致，不影响 A2 vs A1 对照公平性。
2. **相对容量损失观测 `l_k` 与质量/可比掩码 `m_Q,k, m_V,k`**：复用 V2 已认证 `compute_capacity_and_voltage_obs`（严格因果、零未来信息、零真实 SOH/额定容量/域名）。
3. **因果相邻可比容量增量 `u_Q,k`（及 `has_prev_Q,k`）**：
   - 对每条记录按顺序追踪上一条满足 `m_Q == True` 的观测值 `l_prev`；
   - 若当前 `m_Q,k == True` 且此前已有可比记录（`has_prev_Q,k = 1`），`u_Q,k = l_k - l_prev`；
   - 若当前为第一条合法可比记录（`has_prev_Q,k = 0`），`u_Q,k = l_k`（从 `0` 望远增量：`sum u_Q = l_last`）；
   - 若 `m_Q,k == False`，`u_Q,k = 0.0`、`has_prev_Q,k = 0.0`。
4. **冻结内生条件 `a0`** 与 **`record_valid` 掩码**。

每条记录 `k` 输入共享生成网络的拼接张量完全一致（71 维）：
`rec_in = concat(tokens_h0_centered [64], c_Q [4], u_Q [1], has_prev_Q [1], m_V [1])`，并在 `~record_valid` 处严格置零。

### 3.2 参数构成（A1 与 A2 逐模块 100% 对等）
| 子模块 | 网络结构 | 参数量（V3-A1） | 参数量（V3-A2） | 说明 |
|---|---|---:|---:|---|
| `change_ssm.dyn_net` | `Linear(71, 64) -> SiLU -> Linear(64, 50)` | 7,858 | 7,858 | 生成 `gamma_k(1), lam_z(16), w_k(16), b_r(1), b_z(16)` |
| `change_ssm.gain_net` | `Linear(71, 32) -> SiLU -> Linear(32, 2)` | 2,370 | 2,370 | 生成标量增益 `g_d(1), g_r(1)` |
| `change_head.state_proj` | `Linear(36, 128) -> SiLU` | 4,736 | 4,736 | 映射 `S_x = [mean_valid(x_seq), last_valid(x_seq)]` |
| `change_head.query_mlp` | `Linear(135, 64) -> SiLU -> Linear(64, 32) -> SiLU -> Linear(32, 1, bias=False)` | 10,816 | 10,816 | 共享 6 项时间基 + `a0` + 128d `H_change`（末层 `bias=False` 因 `f(t)-f(0)` 恒消去偏置） |
| **可训练总参数 / 实际梯度非零参数** | — | **25,780 / 25,780** | **25,780 / 25,780** | 同类切换 `mode`，零占位死参数，初始态 SHA256 完全一致 |

---

## 4. 硬约束三：共同仿射状态转移与唯一机制差异

状态向量 `x_k = [d_k, r_k, z_k]^T ∈ R^18`（`z_k ∈ R^16`），慢时间单位 `δ = 0.001`（千圈）：

1. **共同先验转移 `x_k^- = Abar_k · x_(k-1) + b_prior,k`**（A1/A2 完全一致）：
   - `d_k^- = d_(k-1) + δ · r_(k-1)`（**无自由神经偏置 `b_d = 0`**，允许早期负值以保留活化信息）
   - `r_k^- = exp(-gamma_k · δ) · r_(k-1) + (δ · SSM_W_MAX / 4 · tanh(raw_w))^T z_(k-1) + δ · SSM_BR_MAX · tanh(raw_b_r)`
   - `z_k^- = exp(-lam_z · δ) · z_(k-1) + (-expm1(-lam_z · δ) / lam_z) · SSM_BZ_MAX · tanh(raw_b_z)`
   - 锁定物理有界域（继承并沿用 V2 已验证有界尺度）：`gamma_k ∈ [0.2, 8.0]`、`lam_z ∈ [0.5, 20.0]`、`SSM_W_MAX = 1.0`、`SSM_BR_MAX = 1.0`、`SSM_BZ_MAX = 4.0`。
2. **非退化有界增益**：
   - `K_d,k = m_Q,eff,k · (0.05 + 0.90 · sigmoid(g_d,k))`（有效观测时强制 `K_d ∈ [0.05, 0.95]`）
   - `K_r,k = m_Q,eff,k · (0.0 + 50.0 · sigmoid(g_r,k))`（继承 V2 `SSM_KR_MAX = 50.0`，无直接写入 `z` 的旁路即 `K_z ≡ 0`）
   - `K_k = [K_d,k, K_r,k, 0, ..., 0]^T`
3. **A1 vs A2 唯一公式开关**：
   - **V3-A1（输入驱动匹配对照）**：`x_k = x_k^- + m_Q,k · K_k · u_Q,k`，即 `Atilde_raw = Abar_k`、`btilde_raw = b_prior,k + K_k · u_Q,k`。
   - **V3-A2（容量创新约束物理 SSM）**：固定观测矩阵 `C_Q = [1, 0, ..., 0]`，`e_Q,k = l_k - C_Q x_k^-`，`x_k = x_k^- + m_Q,k · K_k · e_Q,k`，即 `Atilde_raw = (I - m_Q,k K_k C_Q) Abar_k`、`btilde_raw = (I - m_Q,k K_k C_Q) b_prior,k + K_k · l_k`。
   - **缺失记录合同**：当 `record_valid == False` 时强制 `Atilde_k = I_18, btilde_k = 0`，精确保持状态。全部参数仅依赖合法因果输入，支持并行 Associative Scan 与精确顺序递推对照（Mamba-inspired selective SSM）。

---

## 5. 防物理空心化与双层科学裁决门禁

- **防物理空心化门禁**：若后续冻结状态干预证明去除物理坐标 `d, r` 或置零容量创新 `e_Q` 不造成任何显著输出变化与有效预测信息损失，即使 MAPE 略低亦判为 `PHYSICAL_STATE_BYPASS_NOT_SUPPORTED`。
- **第一层（主因果机制判据 `V3-A2` vs `V3-A1`）**：综合考察（1）两域等权 `Change MAE` 与 `Change MSE` 是否均下降；（2）4 个 `fold × seed` 上至少 `3/4` 单元 `Change MAE` 改善；（3）`source_val` `significant_early_decay` 绝对斜率误差 `|slope_err|` 改善；（4）第 9 节物理保真、增益非退化及 `d/r` 介入诊断通过；（5）`ISU` 超支持区未发生灾难性崩塌。据此输出 `MECHANISM_SUPPORTED ∈ {true, false}`。
- **第二层（历史整机参考 `V3-A2` vs `V3-A0`）**：并列评估整体 `Full MAPE` 与独立 `Change MAE/MSE` 及 `Cross-Term` 抵消结构，单独输出 `OVERALL_MODEL_COMPETITIVE ∈ {true, false}`，最终按第 10.4 节六分类矩阵做出联合研究裁决。
