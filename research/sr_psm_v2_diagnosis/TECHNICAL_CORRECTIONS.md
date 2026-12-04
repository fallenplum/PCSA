# SR-PSM V2-Diagnosis 第 10 节技术修正与口径核查报告

- 规范版本：`sr_psm_v2_diagnosis_v1`
- 核查对象：`research/sr_psm_v2_idea_validation/` 封存报告与 `scripts/sr_psm_v2/` 冻结模型（严格只读、零修改、零重训、零 `optimizer.step()`）
- 对应机器审计工件：[RESEARCH_DECISION.json](RESEARCH_DECISION.json)、[D2_SOURCE_DOMAIN_METRICS.csv](D2_SOURCE_DOMAIN_METRICS.csv)、[INPUT_AUDIT.json](INPUT_AUDIT.json)

---

## 10.1 V2-C1 真实任务梯度有效参数量修正（71,981 vs 73,021）

### 原历史报告记录
在 `research/sr_psm_v2_idea_validation/FINAL_REPORT_ZH.md` 与 `MAIN_METRICS.csv` 中，`V2-C1` 参数量记为 `74,256 / 73,021`。其中 `1,235` 个被排除参数仅对应 `param_mlp` 输出端的 `a, D_c, w`（`3 × (64 + 1) = 195`）与 `beta`（`16 × (64 + 1) = 1,040`），未扣除在 `a = 0` 时同样完全失去任务梯度的 `Lambda` 支路。

### 源码通路机制与冻结权重反向梯度实测
查阅 `scripts/sr_psm_v2/dynamics.py`（L278–285, L338–354）：
- 当 `enable_damage_feedback = False`（即 `V2-C1`）时，`predict_ode_parameters()` 将 `a` 恒置 `0`、将 `D_c, w` 替换为常数，并将 `beta` 恒置 `0` 向量（上述 `195 + 1,040 = 1,235` 个权重/偏置从前向计算图断开）。
- 虽然 `Lambda`（对应 `dynamics.param_mlp.2.{weight,bias}` 第 5–20 行，共 `16 × 64 + 16 = 1,040` 参数）在 `z_nb = exp(-s * Lambda) * z0` 中仍位于计算图内（故 PyTorch Autograd 中其 `.grad` 张量存在而非 `None`，即 `structurally_none_params = 0`），但紧随其后的 `bz_nb = (beta * tanh(z_nb)).sum(-1)` 中 `beta = 0`，致使 `∂L / ∂Lambda ≡ 0` 严格恒为零。

在零权重更新（`optimizer_steps = 0`，验证前后全参数州字典 SHA256 完全一致：`pre_post_state_sha_match = true`）条件下，沿严格 `K100 + 0.25 * K_aux` P1-B1 任务损失对 `ISU_ILCC__V2-C1__2024` 与 `ISU_ILCC__V2-C2__2024` 执行单批实测反向传播，结果如下：

| 参数统计维度 | `V2-C1 (a=0)` | `V2-C2 (a>=0)` | 机制说明 |
|---|---:|---:|---|
| 总参数量 (`total_params`) | 74,256 | 74,256 | 模型定义总标量参数 |
| `requires_grad = True` 参数量 | 74,256 | 74,256 | 全部注册于 `AdamW` 参数组 |
| 受 `weight_decay = 0.01` 作用参数量 | 74,256 | 74,256 | 零任务梯度参数在未屏蔽时仍受衰减项影响 |
| 严格 `grad is None` 参数量 (`structurally_none`) | 0 | 0 | `Lambda` 仍与计算图相连 |
| 计算图相连但任务梯度严格为 `0.0` 参数量 (`connected_exact_zero`) | **2,275** | **0** | `feedback_a_Dc_w (195) + beta (1,040) + Lambda (1,040)` |
| **实际非零任务梯度参数量 (`task_gradient_nonzero`)** | **71,981** | **74,256** | **修正后真实任务有效参数：`71,981`**（比历史多排除 `1,040`） |

`param_mlp.2` 输出行实测 `max_abs_grad` 对比：
- `V2-C1`：`r_b` 行（weight `0.01603`, bias `0.01728`）与 `gamma` 行（weight `0.00111`, bias `0.00112`）均非零；`feedback_a_Dc_w`、`Lambda`、`beta` 全部 `nonzero_count = 0, max_abs_grad = 0.0`。
- `V2-C2`：全部 5 个分支 `nonzero_count` 等于各自 `numel`（合计 `74,256 / 74,256` 均具非零任务梯度）。

---

## 10.2 V2-C2 膝点（Knee / D_c）触发口径核查

此前报告表述 "`C2` 在 `ISU_ILCC` 目标域全部 `142 / 142` 颗电池上触发 `D(s) >= D_c`" 源于完整 `5000` 圈查询网格上的触发统计。本轮在不开发新膝点检测算法前提下，复用原有两折线客观判据与实际标签掩码，将三类口径严格拆分如下（详见 [RESEARCH_DECISION.json](RESEARCH_DECISION.json) `technical_corrections.sec_10_2_c2_knee_scope`）：

| 单元 | Split | 电池总数 | 口径 A：完整 5000 查询网达到 `D_c`（平均触发圈） | 口径 B：真实有效观测标签区间内达到 `D_c`（平均触发圈） | 口径 C：客观两折线检测真实膝点数 vs 预测膝点数（观测区间） |
|---|---|---:|---:|---:|---:|
| `ISU_ILCC__V2-C2__2024` | `source_val` | 42 | 42 / 42 (2283.3 cy) | **0 / 42** (NA) | 真实 28 vs 预测 10 |
| `ISU_ILCC__V2-C2__1234` | `source_val` | 42 | 42 / 42 (1683.5 cy) | **0 / 42** (NA) | 真实 28 vs 预测 10 |
| `ISU_ILCC__V2-C2__2024` | `target` (`post_hoc`) | 142 | 142 / 142 (1175.7 cy) | **40 / 142** (1220.6 cy) | 真实 34 vs 预测 31 |
| `ISU_ILCC__V2-C2__1234` | `target` (`post_hoc`) | 142 | 142 / 142 (1079.0 cy) | **44 / 142** (1111.0 cy) | 真实 34 vs 预测 27 |
| `MATR__V2-C2__2024` | `source_val` | 46 | 44 / 46 (1674.6 cy) | **0 / 46** (NA) | 真实 24 vs 预测 10 |
| `MATR__V2-C2__1234` | `source_val` | 46 | 44 / 46 (1486.2 cy) | **0 / 46** (NA) | 真实 24 vs 预测 12 |
| `MATR__V2-C2__2024` | `target` (`post_hoc`) | 103 | 103 / 103 (1707.3 cy) | **5 / 103** (1651.8 cy) | 真实 103 vs 预测 87 |
| `MATR__V2-C2__1234` | `target` (`post_hoc`) | 103 | 103 / 103 (2120.3 cy) | **0 / 103** (NA) | 真实 103 vs 预测 1 |

**修正结论**：
1. 历史上 "`142/142`" 仅成立在 **口径 A（完整 5000 圈未来查询网格）** 上，包含大量超过单颗电池真实寿命终止点的无标签纯外推时段；
2. 若限制在 **口径 B（真实有效标签寿命区间内）**，`ISU_ILCC` 目标域仅 `40/142`（`2024`）和 `44/142`（`1234`）实际跨过 `D_c`，`source_val` 上更是 `0/42` 与 `0/46`，`MATR` 目标域上仅 `5/103`（`2024`）和 `0/103`（`1234`）；
3. **口径 C（两折线斜率拐点）** 显示，即使未跨过 `D_c`，在阈值 `D_c` 附近连续 `sigmoid((D - D_c)/w)` 带来的斜率抬升及部分轨迹折弯已使 `MATR__2024` 出现 `87/103` 个观测区内折弯，而 `MATR__1234` 因 `D_c` 平均延后至 `2120.3` 圈仅检测到 `1/103` 个观测区内折弯。三类口径必须严格区分。

---

## 10.3 数值回放精度与“源验证 MAPE”聚合口径核查

### 回放一致性验证
依据 `SOURCE_SELECTIONS_SEALED.json` 与本轮冻结重算（[D1_MAIN_METRICS.csv](D1_MAIN_METRICS.csv)、[D2_SOURCE_DOMAIN_METRICS.csv](D2_SOURCE_DOMAIN_METRICS.csv)）：
- 全部 8 个新训练 `V2-C1/C2` 单元的独立回放差 `max_new_source_replay_diff = 0.0`；4 个复用 `V2-C0 (Route-10)` 单元的 `max_c0_source_replay_diff = 5.60e-6`（FP32 `Dense/Query` 存盘舍入量级）。
- `ISU_ILCC` 目标域超源支持三口径按 `P3_PROTOCOL_CORRECTION.md` 原样复现无误（`dense_past_sparse_gt3187` 11 电池 / 6,566 点、`dense_past_dense_gt3197` 11 电池 / 6,459 点、`true_sparse_query_gt3187` 10 电池 / 164 点）。

### `source_val` 三种聚合口径的显著差异与记录修正
历史报告 `FINAL_REPORT_ZH.md` 第 1 节汇总表将选模参照列标为 **`源验证 Point MAPE`**（`3.0086% -> 2.3079%`），而 `SOURCE_SELECTIONS_SEALED.json` 中真实用于早停选模的标准认证指标为 **`source_val_macro_MAPE`（域等权均值 `cert_macro_MAPE`）**。下表将三类聚合口径在 `source_val` 全窗（`full`）逐一核对：

| 折 / 种子 | `V2-C0` 点加权 `point_MAPE` | `V2-C1` 点加权 `point_MAPE` | `V2-C0` 域等权 `cert_macro` | `V2-C1` 域等权 `cert_macro` | `V2-C0` 电池等权 `cell_macro` | `V2-C1` 电池等权 `cell_macro` |
|---|---:|---:|---:|---:|---:|---:|
| `ISU_ILCC / 2024` | **2.4066%** | 2.6640% (`+0.2574`) | **2.6054%** | 2.8025% (`+0.1971`) | **2.3829%** | 2.6522% (`+0.2693`) |
| `ISU_ILCC / 1234` | 2.4021% | **2.3261%** (`-0.0760`) | 2.4125% | **2.3254%** (`-0.0871`) | 2.3990% | **2.2783%** (`-0.1207`) |
| `ISU_ILCC` 2 种子均值 | **2.4044%** | 2.4951% (`+0.0907`) | **2.5089%** | 2.5640% (`+0.0550`) | **2.3910%** | 2.4653% (`+0.0743`) |
| `MATR / 2024` | 3.6243% | **2.1391%** (`-1.4852`) | 2.6190% | **2.2192%** (`-0.3997`) | 2.8681% | **2.1331%** (`-0.7350`) |
| `MATR / 1234` | 3.6015% | **2.1023%** (`-1.4992`) | 2.8943% | **2.2725%** (`-0.6218`) | 3.0959% | **2.1256%** (`-0.9703`) |
| `MATR` 2 种子均值 | 3.6129% | **2.1207%** (`-1.4922`) | 2.7566% | **2.2459%** (`-0.5108`) | 2.9820% | **2.1294%** (`-0.8526`) |
| **2 折等权均值** | 3.0086% | **2.3079%** (`-0.7007`) | 2.6328% | **2.4049%** (`-0.2279`) | 2.6865% | **2.2973%** (`-0.3892`) |

**关键发现**：
1. 历史报告的 `3.0086% -> 2.3079%`（`-0.7007 pp`）因采用 **`point_MAPE`**（点加权）而被严重放大：长循环高点数域（如 `HUST` 1,506 点/电池、`ISU_ILCC` 1,021 点/电池）上 `V2-C0` 误差偏高（`MATR` 折中 `HUST` 3.93%–4.94%、`ISU_ILCC` 3.83%–4.23%），而 `V2-C1` 将其压至 `2.16%–2.21%`；按标准认证域等权 **`cert_macro_MAPE`** 核算，2 折总改善实为 **`2.6328% -> 2.4049%`（`-0.2279 pp`）**，仅为点加权差幅的三分之一；
2. 更关键的是，**`ISU_ILCC` 折的 `source_val` 上，`V2-C1` 在所有三种聚合口径下两种子均值均未优于 `V2-C0`**（均略逊 `+0.055 ~ +0.091 pp`）；`V2-C1` 的源验证全面胜出**几乎全部发生在 `MATR` 折**（`MATR` 验证集中包含大量 `HUST`、`ISU_ILCC`、`Stanford_2` 长寿验证样本），而在目标域上恰好又暴露于 `MATR` Anchor 偏移问题。
3. 历史文件均予以原封保留；上述聚合口径分化已完整收录于 [D2_SOURCE_DOMAIN_METRICS.csv](D2_SOURCE_DOMAIN_METRICS.csv) 与 [RESEARCH_DECISION.json](RESEARCH_DECISION.json)。
