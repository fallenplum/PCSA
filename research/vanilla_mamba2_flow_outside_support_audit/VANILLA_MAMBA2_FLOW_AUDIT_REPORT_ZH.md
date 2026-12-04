# Vanilla-Mamba2-Flow（100,525 参数）ISU_ILCC 超源支持离线只读审计报告

- **审计性质**：严格只读离线审计（零新增训练、零微调、零重选模、零修改历史归档）。
- **认证依据**：
  - 390-unit 公开认证表：`research/mamba3_direct_10lodo_v1/comparison/final_validated/DOMAIN_SEED_WINDOW_METRICS.csv`、`ARRAY_REPLAY_AUTHENTICATION.json`
  - 6 份经 SHA256 精确核验的服务器封存 `ISU_ILCC` `target.npz` 预测数组（`Vanilla-Mamba2-Flow` 与 `Mamba3-Flow` 各 3 个种子：`1234, 2024, 31415`）
  - 2 份 P3 认证 `Route-10` 预测数组（`2024, 1234`）与原生源码（`scripts/common_flow_state_encoder_factorial/model.py`、`scripts/state_dynamics_shared_flow/model.py`、`src/models/battery_mamba_prefix_future/model.py`、`configs/viq_only_10lodo_v1/SPEC.json`）

---

## 1. `DOMAIN_SEED_WINDOW_METRICS.csv` 直读提取与离线数组重放核验

在 `DOMAIN_SEED_WINDOW_METRICS.csv` 中，窗名 `outside_source_query_range` 对应 **dense `cycle > 3187`**（`11 颗电池 / 6,566 点`），其数值经本地从 SHA256 认证的 `.npz` 原生数组离线重放（`native_SOH = 0.8 + 0.2 * encoded`, float64）**绝对差全部严格为 `0.0`**：

| 模型 | Seed | `DOMAIN_SEED_WINDOW_METRICS.csv` (`MAPE`) | 离线数组重放 `Macro MAPE` | 重放 `abs_diff` | `cells / points` | 封存 `target.npz` SHA256 前 16 位 |
|---|---|---:|---:|---:|---:|---|
| `Vanilla-Mamba2-Flow` | `1234` | 34.354773% | 34.354773% | `0.0` | `11 / 6566` | `82afbb206eef475e` |
| `Vanilla-Mamba2-Flow` | `2024` | 25.724890% | 25.724890% | `0.0` | `11 / 6566` | `9493e5e322436962` |
| `Vanilla-Mamba2-Flow` | `31415` | 23.849085% | 23.849085% | `0.0` | `11 / 6566` | `f5de5540f92c51cd` |
| `Mamba3-Flow` | `1234` | 33.790961% | 33.790961% | `0.0` | `11 / 6566` | `43118f0ce123d510` |
| `Mamba3-Flow` | `2024` | 29.007060% | 29.007060% | `0.0` | `11 / 6566` | `fbe3ec38d7a00ece` |
| `Mamba3-Flow` | `31415` | 29.329440% | 29.329440% | `0.0` | `11 / 6566` | `3da6f8b1a06600d8` |

---

## 2. 三种严格超支持口径的完整指标与样本数核对

真实样本核对确认（11 颗长寿命电池的 `anchor_capacity_state` 全部为 `1`，即 `full` 与 `anchor-valid` 交集完全重合，MSE 恒等式误差 `<= 2.78e-17`）：
1. **`dense_gt3187`**（`cycle > 3187`）：**`11` 颗 / `6,566` 点**。
2. **`dense_gt3197`**（`cycle > 3197`）：**`11` 颗 / `6,459` 点**。
3. **`true_sparse_query_gt3187`**（原生 `128` 稀疏查询网格中 `> 3187` 的 47 个坐标）：**`10` 颗 / `164` 点**。
   - **10 vs 11 颗精确原因**：第 1 个超 3187 稀疏查询坐标为 **`3226`**，而电池 `ISU-ILCC_G1C2.pkl` 的最大有效循环为 **`3204`**（`< 3226`），因此该电池仅含 dense 点（17 点 `>3187` / 7 点 `>3197`），无任何稀疏查询坐标点；其余 10 颗共计精确 `164` 点（`Vanilla-Mamba2-Flow`、`Mamba3-Flow` 与 `Route-10` 共用同一 128 点查询网格）。

### 汇总对比表（全指标见 [VANILLA_MAMBA2_FLOW_OUTSIDE_SUPPORT_METRICS.csv](./VANILLA_MAMBA2_FLOW_OUTSIDE_SUPPORT_METRICS.csv)）

| 模型 & 种子口径 | 定义 (`cells/pts`) | Macro MAPE | Point MAPE | Anchor MAE | Change MAE | Change Bias | Change MSE | Cross-Term |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Vanilla-Mamba2-Flow` (3-seed 均)** | `dense_gt3187` (`11/6566`) | **27.9762%** | 28.9534% | **0.0418** | 0.2808 | -0.2808 | 0.08257 | -0.02392 |
| **`Vanilla-Mamba2-Flow` (3-seed 均)** | `dense_gt3197` (`11/6459`) | **27.8294%** | 28.9499% | **0.0418** | 0.2790 | -0.2790 | 0.08166 | -0.02387 |
| **`Vanilla-Mamba2-Flow` (3-seed 均)** | `sparse_gt3187` (`10/164`) | **27.8489%** | 28.9296% | **0.0442** | 0.2815 | -0.2815 | 0.08319 | -0.02543 |
| `Vanilla-Mamba2-Flow` (2-seed `2024,1234`) | `dense_gt3187` (`11/6566`) | 30.0398% | 31.0535% | 0.0428 | 0.2995 | -0.2995 | 0.09332 | -0.02625 |
| `Vanilla-Mamba2-Flow` (2-seed `2024,1234`) | `dense_gt3197` (`11/6459`) | 29.8975% | 31.0517% | 0.0428 | 0.2977 | -0.2977 | 0.09235 | -0.02620 |
| `Vanilla-Mamba2-Flow` (2-seed `2024,1234`) | `sparse_gt3187` (`10/164`) | 29.9414% | 31.0352% | 0.0453 | 0.3003 | -0.3003 | 0.09406 | -0.02785 |
| `Mamba3-Flow` (3-seed 均) | `dense_gt3187` (`11/6566`) | 30.7092% | 31.7592% | 0.0448 | 0.3078 | -0.3078 | 0.09693 | -0.02810 |
| `Mamba3-Flow` (3-seed 均) | `dense_gt3197` (`11/6459`) | 30.5692% | 31.7591% | 0.0448 | 0.3061 | -0.3061 | 0.09595 | -0.02805 |
| `Mamba3-Flow` (3-seed 均) | `sparse_gt3187` (`10/164`) | 30.6120% | 31.7402% | 0.0473 | 0.3088 | -0.3088 | 0.09775 | -0.02982 |
| `Mamba3-Flow` (2-seed `2024,1234`) | `dense_gt3187` (`11/6566`) | 31.3990% | 32.4806% | 0.0477 | 0.3169 | -0.3169 | 0.10262 | -0.03088 |
| **`Route-10` (2-seed `2024,1234`)** | `dense_gt3187` (`11/6566`) | **16.2697%** | **15.6672%** | 0.0575 | **0.1570** | **-0.1461** | **0.03423** | -0.01391 |
| **`Route-10` (2-seed `2024,1234`)** | `dense_gt3197` (`11/6459`) | **16.1448%** | **15.6477%** | 0.0575 | **0.1556** | **-0.1444** | **0.03358** | -0.01373 |
| **`Route-10` (2-seed `2024,1234`)** | `sparse_gt3187` (`10/164`) | **16.0992%** | **15.5867%** | 0.0569 | **0.1508** | **-0.1376** | **0.03251** | -0.01251 |

> 注：历史 `Route-10`（P3）仅训练 `2024` 与 `1234` 两个种子，无 `31415` 种子。

---

## 3. 11 颗长寿命电池逐电池对比（同种子 `dense > 3187`）

完整三定义逐电池明细见 [ISU_LONG_LIFE_11CELLS_PER_BATTERY.csv](./ISU_LONG_LIFE_11CELLS_PER_BATTERY.csv)。以下列出 `dense_gt3187` 同种子对比结果：

| Battery ID | 最大圈 / 点数 | `2024` `Route-10` | `2024` `Mamba3-Flow` | `2024` `Vanilla-M2-Flow` | `1234` `Route-10` | `1234` `Mamba3-Flow` | `1234` `Vanilla-M2-Flow` | `31415` `M2` (`M3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ISU-ILCC_G18C1.pkl` | 3483 / 275 | **12.15%** | 26.19% | 22.78% | **28.57%** | 31.01% | 31.61% | 20.75% (26.48%) |
| `ISU-ILCC_G1C1.pkl` | 3324 / 128 | **28.64%** | 34.28% | 31.46% | **18.35%** | 38.88% | 39.29% | 30.31% (34.79%) |
| `ISU-ILCC_G1C2.pkl` | 3204 / 17 | **24.68%** | 30.90% | 27.96% | **15.48%** | 35.76% | 36.15% | 26.79% (31.45%) |
| `ISU-ILCC_G49C4.pkl` | 3558 / 344 | **19.03%** | 26.79% | 23.47% | **27.58%** | 31.85% | 32.36% | 21.84% (27.21%) |
| `ISU-ILCC_G50C3.pkl` | 3343 / 147 | **7.39%** | 28.93% | 25.95% | **12.77%** | 33.87% | 34.39% | 23.62% (29.36%) |
| `ISU-ILCC_G57C2.pkl` | 4887 / 1589 | **11.10%** | 31.02% | 27.46% | **17.28%** | 35.53% | 36.21% | 25.51% (31.08%) |
| `ISU-ILCC_G57C3.pkl` | 4830 / 1547 | **12.30%** | 31.22% | 27.69% | **17.24%** | 35.74% | 36.40% | 25.75% (31.30%) |
| `ISU-ILCC_G57C4.pkl` | 4904 / 1598 | **10.32%** | 30.74% | 27.16% | **16.33%** | 35.27% | 35.95% | 25.21% (30.80%) |
| `ISU-ILCC_G59C2.pkl` | 3269 / 73 | **3.90%** | 24.77% | 21.69% | **0.93%** | 30.05% | 30.57% | 19.19% (25.39%) |
| `ISU-ILCC_G6C2.pkl` | 3978 / 730 | **15.57%** | 28.86% | 25.34% | **27.59%** | 33.47% | 34.11% | 23.41% (29.04%) |
| `ISU-ILCC_G6C4.pkl` | 3315 / 118 | **7.99%** | 25.38% | 22.01% | **22.74%** | 30.27% | 30.87% | 19.94% (25.72%) |

**逐电池关键事实**：
- 在 `2024` 与 `1234` 两个匹配种子上，**`Route-10` 在全部 11 颗长寿命电池上均（11/11 × 2 种子）严格优于 `Vanilla-Mamba2-Flow` 与 `Mamba3-Flow`**；后两者均表现出一致的系统性负偏置坍塌（`Change_Bias ≈ -0.25` 至 `-0.34`，而 Anchor MAE 反而低于 `Route-10`，证明错误完全源于 Flow 未来轨迹外推而非 Anchor）。
- 在 `2024` 和 `31415` 种子上，`Vanilla-Mamba2-Flow` 全面优于 `Mamba3-Flow`；但在 `1234` 种子上两者几乎相当（`34.35%` vs `33.79%`）。

---

## 4. `Vanilla-Mamba2-Flow`（100,525 参数）原生源码与架构审计

经核对原生类 `PooledStateDynamicsFlow(backbone='M', r=16)`（由 `SelfReferenceFlow` 在 `sr_arm='PM16'` 模式下继承调用）及 `MaskedMamba2` / `DenseMamba2` 源码，确认精确总参数量 `100,525`，完整结构如下：

### 4.1 Mamba2 模块分布与精确超参数
- **Mamba2 Block 总数**：共 **3 个 `MaskedMamba2` Block**（包裹在 `StandardBlock` 内：前置 `LayerNorm(64)` + `MaskedMamba2` + `Dropout(0.1)` + 残差连接 `x + dropout(mixer(norm(x)))`）。
  1. **`local.mixer`（1 个圈内相编码 Block，`13,620` 参数）**：处理每相 15 个 patch token（每个 patch 10 个采样点，`frontend` 将 40 维输入投影到 64 维，`2,880` 参数）。
     - `d_model = 64`，`expand = 1`（`d_inner = 64`），`d_state = 4`，`headdim = 16`，`nheads = 4`，`ngroups = 1`（全头共享 1 组 `B, C`），`d_conv = 4`（depthwise `Conv1d`, `groups=72`, kernel=4, bias=True）。
     - `in_proj`: `Linear(64, 140, bias=False)` -> 拆分为 `z[64], xbc[64+4+4=72], dt[4]`；`out_proj`: `Linear(64, 64, bias=False)`。
  2. **`condition_blocks[0..1].mixer`（2 个跨圈历史前缀 Block，各 `28,216` 参数，共 `56,432` 参数）**：处理前 `cutoff <= 100` 圈的 64 维循环 token（由 `cycle_projection: Linear(132, 64)` 生成，`8,512` 参数 + 正弦 `record_position(100, 64)`），末层接 `condition_norm: LayerNorm(64)`（`128` 参数）。
     - `d_model = 64`，`expand = 2`（`d_inner = 128`），`d_state = 16`，`headdim = 16`，`nheads = 8`，`ngroups = 1`（全头共享 1 组 `B, C`），`d_conv = 4`（depthwise `Conv1d`, `groups=160`, kernel=4, bias=True）。
     - `in_proj`: `Linear(64, 296, bias=False)` -> 拆分为 `z[128], xbc[128+16+16=160], dt[8]`；`out_proj`: `Linear(128, 64, bias=False)`。
- **算子方程细节（`dense_ssd`）**：
  - 并非官方融合 CUDA chunk kernel，而是等价的 $O(L^2)$ 精确下三角因果显式展开（FP32/FP64 累加）；对无效 token（`valid=False`）输入严格置零并输出置零。
  - 状态衰减：$A = -\exp(A_{\text{log}})$（标量参数向量维度 `nheads`），步长 $\Delta = \text{softplus}(dt + dt_{\text{bias}})$；`B, C` 经 `in_proj` 后同 `x` 一起通过因果 `Conv1d + SiLU` 激活。
  - **D skip 与门控**：逐头可学习残差跳跃 `x * D`（`D` 维度为 `nheads`）；内部规范化采用 `GatedRMSNorm(y, z)`（`RMSNorm(y * SiLU(z)) * weight`），随后无偏置 `out_proj` 并接外层 Dropout(0.1) + 残差相加。

### 4.2 Flow 读出头与 Mamba2 作用域结论
- **前缀总结与 Flow 状态初始化（无 Mamba2、无闭环观测器）**：
  - 对 2 层跨圈 `MaskedMamba2` 输出的有效前缀 `x[:, :cutoff]` 取均值 `mean(64)` 与末条 `last(64)` 拼成 `summary(128)`。
  - `condition_pool`（`128 -> 64 -> 16`，`9,296` 参数）输出条件向量 `c(16)`；`state_projection`（`128 -> 40 -> 16` + `tanh`，`5,816` 参数）直接投影得到初始 16 维状态 `state`。
  - `anchor_head`（`32 -> 32 -> 1`，`1,089` 参数）以 `[state, c]` 预测绝对锚点 `anchor`。
  - `generator_f`（`16 -> 32 -> 32`，`1,600` 参数）从 `c` 生成 16 维对角衰减率 `rate = softplus(...) + 1e-4` 与渐近目标均值 `mean = tanh(...)`。
- **未来递推方程（解析 Flow + MLP 解码器）**：
  - 对固定 128 个未来查询坐标 `q ∈ [101..5000]`（$\tau = (q - \text{cutoff})/1000$），完全使用封闭解析对角线性流：
    $$z(\tau) = e^{-\text{rate}\cdot\tau}\, z_0 + \left(1 - e^{-\text{rate}\cdot\tau}\right)\text{mean}$$
  - 经逐点读出网络 `decoder`（`Linear(16, 64) -> GELU -> Linear(64, 1, bias=False)`，`1,152` 参数）计算相对变化 `decoder(z(τ)) - decoder(z_0)` 并与 `anchor` 相加（`q == cutoff` 处硬置零），推理时线性插值至 5000 圈。
- **最终定论**：**`Vanilla-Mamba2-Flow` 中的全部 3 个 `MaskedMamba2` Block 均仅用于前 `cutoff <= 100` 圈的早期前缀编码；未来长视距轨迹递推完全不经过 Mamba2，而是由 16 维无外生观测的封闭对角指数流 + MLP 解码器一次性生成。**
- **锁定训练配置（`configs/viq_only_10lodo_v1/SPEC.json`）**：FP32 精度、AdamW（`lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01`）、`effective_batch=32 / microbatch=8`、`clip=1.0`、主截止 `K=100` + 辅截止 `[40, 60, 80]` 权重 `0.25`、`max_updates=4000`、早停 `patience=10 after 1500 min 2500`、选模严格按 `full_K100_native_point_weighted_MAPE`。

---

## 5. 交付产物与只读安全核验

- 汇总统计表：[VANILLA_MAMBA2_FLOW_OUTSIDE_SUPPORT_METRICS.csv](./VANILLA_MAMBA2_FLOW_OUTSIDE_SUPPORT_METRICS.csv)
- 11 颗电池逐电池对比表：[ISU_LONG_LIFE_11CELLS_PER_BATTERY.csv](./ISU_LONG_LIFE_11CELLS_PER_BATTERY.csv)
- 本审计报告：[VANILLA_MAMBA2_FLOW_AUDIT_REPORT_ZH.md](./VANILLA_MAMBA2_FLOW_AUDIT_REPORT_ZH.md)
- 全程零新增训练、零微调、零重选模，历史认证归档与源码均未作任何修改。
