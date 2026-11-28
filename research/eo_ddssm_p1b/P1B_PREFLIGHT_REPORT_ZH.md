# EO-DDSSM P1-B0 + P1-B-Preflight 验收报告（非对称电化学反馈路由）

## 0. 验收状态与硬协议合规总览

- **Preflight 总体状态**：**`PASS`**（本轮严格停止在 P1-B1 正式训练启动之前；未启动 P1-B1、P2-A rev3、P2-B 或 P3 十域实验）
- **基准提交**：`22ca5efddbf543dd9130f80ceef84537be9850df`（`fallenplum/PCSA`）
- **执行硬件与环境**：全部 GPU 实验均在远程服务器单张专用 **NVIDIA RTX A6000（48 GB）** 上串行执行（PyTorch `2.4.1+cu121`，CUDA `12.1`，FP32 且 TF32 关闭），**未使用本机 RTX 4060**。
- **关键硬协议核验**：
  - **`target_reads`**：**`0`**（全程仅使用已认证 `source-train` / `source-val` 划分与 R1 静态缓存，未触碰任何目标域文件）。
  - **正式训练单元数量**：**`0`**（仅执行 P1-B0 零训练离线诊断、性能计时临时态与 8 次 100 步丢弃式冒烟）。
  - **协议违规数量**：**`0`**（`lambda_V = 0` 硬锁定，无额外正则/一致性/隐式 Anchor 监督，无内生 Anchor `detach`，保留 `K40/K60/K80` 辅助前缀轮换、`effective_batch = 32`、`microbatch = 8`、FAIR batch 顺序与历史认证评分器）。
  - **四臂独立复算参数量**：`Route-11`、`Route-00`、`Route-10`、`Route-01` 可训练参数量均为 **`101,459`**，且 `state_dict` 参数键与历史 `M10-NoVoltageLoss` / `M10-DoubleOff` 完全一致，零参数复制。

---

## 1. P1-B0：零训练离线重组与源验证 Jacobian 诊断（`source-val` 限定）

### 1.1 离线重组结果（`P1B0_RECOMBINATION.csv`）

在 `ISU_ILCC`（42 颗 `source-val` 电池）与 `MATR`（46 颗 `source-val` 电池，44 颗合法 anchor）上复算 8 个已封存 P1-A checkpoint（`M10-NoVoltageLoss` 与 `M10-DoubleOff` × 双折 × 双种子），与历史 `source_predictions.npz` 最大绝对偏差精确为 **`0.0`**，认证评分器 `metrics.py` 独立复算偏差 **`0.0`**，配对误差分解恒等式 `traj_MSE = anchor_MSE + change_MSE + cross_term` 最大误差 **`3.90e-18`**。

**表 1：`source-val` `full` 窗口离线重组主结果（paired seed mean 与等折均值）**

| Fold | 臂名 | Anchor / Change 来源 | 认证 Point MAPE (%) | 认证 Macro MAPE (%) | Macro MAE | 域均 Anchor MAE | 域均 Anchor Bias | 域均 Change MAE | 域均 Change Bias | 域均 Cross-Term |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ISU_ILCC | `Offline-11` | NoVoltageLoss / NoVoltageLoss | **2.5888** | **2.6577** | **0.02352** | 0.01941 | -0.00949 | 0.02448 | +0.01558 | -0.000735 |
| ISU_ILCC | `Offline-00` | DoubleOff / DoubleOff | 2.6980 | 3.1568 | 0.02771 | **0.01819** | +0.00432 | **0.01888** | +0.00988 | -0.000073 |
| ISU_ILCC | `Offline-10` | NoVoltageLoss / DoubleOff | 2.8756 | 2.8765 | 0.02569 | 0.01941 | -0.00949 | **0.01888** | +0.00988 | -0.000316 |
| ISU_ILCC | `Offline-01` | DoubleOff / NoVoltageLoss | 3.0885 | 3.7542 | 0.03270 | **0.01819** | +0.00432 | 0.02448 | +0.01558 | -0.000040 |
| MATR | `Offline-11` | NoVoltageLoss / NoVoltageLoss | 3.4443 | **2.9107** | **0.02601** | **0.01546** | -0.00436 | **0.02125** | +0.00469 | -0.000534 |
| MATR | `Offline-00` | DoubleOff / DoubleOff | 3.4872 | 4.0481 | 0.03526 | 0.02600 | +0.01546 | 0.02312 | +0.00899 | -0.000344 |
| MATR | `Offline-10` | NoVoltageLoss / DoubleOff | 3.4441 | 3.0230 | 0.02688 | **0.01546** | -0.00436 | 0.02312 | +0.00899 | -0.000580 |
| MATR | `Offline-01` | DoubleOff / NoVoltageLoss | **3.3509** | 3.6085 | 0.03161 | 0.02600 | +0.01546 | **0.02125** | +0.00469 | -0.000570 |
| **等折均值** | **`Offline-11`** | NoVoltageLoss / NoVoltageLoss | **3.0165** | **2.7842** | **0.02476** | **0.01743** | -0.00692 | 0.02286 | +0.01013 | **-0.000634** |
| **等折均值** | **`Offline-00`** | DoubleOff / DoubleOff | 3.0926 | 3.6024 | 0.03149 | 0.02210 | +0.00989 | **0.02100** | +0.00944 | -0.000209 |
| **等折均值** | **`Offline-10`** | NoVoltageLoss / DoubleOff | 3.1599 | 2.9497 | 0.02628 | **0.01743** | -0.00692 | **0.02100** | +0.00944 | -0.000448 |
| **等折均值** | **`Offline-01`** | DoubleOff / NoVoltageLoss | 3.2197 | 3.6814 | 0.03215 | 0.02210 | +0.00989 | 0.02286 | +0.01013 | -0.000305 |

- **逐种子细节**：`Offline-10` 仅在 `MATR s2024`（`ptMAPE 3.4914%` vs `Offline-11 3.5131%`）与 `MATR s1234` 宏平均（`macMAPE 3.0766%` vs `3.1567%`）微弱优于 `Offline-11`，而在 `ISU_ILCC s1234` 上明显恶化（`ptMAPE 3.2409%` vs `Offline-11 2.7488%` / `Offline-00 2.4631%`）。各预测距离窗口（`near / mid / far800 / far1000 / tail`）中，等折均值下 `Offline-10` 在 `near / mid / far800 / far1000` 均未能击败 `Offline-11`（仅在 `tail` 点加权 MAPE `5.3390%` 略优于 `Offline-11 5.4537%`，但仍差于 `Offline-00 4.6531%`）。
- **B0 核心判读（完整保留负结果）**：
  - **在组件层面存在清晰互补**：在等折均值下，`Offline-10` 确实同时继承了更优的 Anchor（`0.01743` vs `Offline-00 0.02210`）和更优的 Change（`0.02100` vs `Offline-11 0.02286`）。
  - **但离线跨 checkpoint 拼接不支持端到端轨迹误差互补**：`Offline-10` 在等折全量 `cert_point_MAPE`（`3.1599%`）和 `cert_macro_MAPE`（`2.9497%`）上**均不及 `Offline-11`**（`3.0165%` / `2.7842%`）。直接机理在于 **Cross-Term 损失**：单一 checkpoint `NoVoltageLoss` 联合训练出的负向 Anchor 偏置（`-0.00692`）与正向 Change 偏置（`+0.01013`）产生了较强的负交叉项对消（`dom_cross_term = -0.000634`，`ISU s1234` 高达 `-0.000900`）；跨 checkpoint 硬拼接破坏了该共同偏置配对（`ISU s1234` 交叉项从 `-0.000900` 衰减至 `-0.000137`），导致净轨迹误差反而上升。
  - **解释边界**：`Offline-10` 为独立 checkpoint 的输出级硬拼接，无法反映共享权重端到端联合训练（`Route-10`）中 Anchor/Change 协同适配与隐式 Anchor 漂移行为。

### 1.2 源验证 Jacobian 复算（`P1B0_JACOBIAN.csv`）

对全部 8 个 `NoVoltageLoss` 与 `DoubleOff` checkpoint 固定 `H` 独立计算 `J_a(t) = ∂[f(H,a,t) − f(H,a,0)]/∂a`（全部 8 单元 `t=0` 精确为 `0.0`，autograd 与 `±1e-3` 有限差分最大偏差 `1.24e-4`–`1.65e-3`）：

| Fold | Seed | Checkpoint | `full` Mean `\|J\|` | `full` Median `\|J\|` | `full` P95 `\|J\|` | `full` Max `\|J\|` | `tail` Mean `\|J\|` | `+0.05` SOH 均值 `\|ΔD\|` | `-0.05` SOH 均值 `\|ΔD\|` | Autograd vs FD 最大差 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ISU_ILCC | 2024 | `M10-NoVoltageLoss` | 0.01521 | 0.01729 | 0.02420 | 0.02604 | 0.01806 | 0.000758 | 0.000764 | 3.30e-04 |
| ISU_ILCC | 2024 | `M10-DoubleOff` | 0.01516 | 0.01605 | 0.02785 | 0.02996 | 0.01805 | 0.000757 | 0.000760 | 5.24e-04 |
| ISU_ILCC | 1234 | `M10-NoVoltageLoss` | 0.01286 | 0.01390 | 0.01953 | 0.02110 | 0.01475 | 0.000638 | 0.000648 | 2.84e-04 |
| ISU_ILCC | 1234 | `M10-DoubleOff` | **0.02236** | 0.01908 | **0.05079** | **0.06050** | **0.02635** | **0.001113** | **0.001122** | 1.65e-03 |
| MATR | 2024 | `M10-NoVoltageLoss` | 0.00929 | 0.00934 | 0.01872 | 0.02200 | 0.01096 | 0.000459 | 0.000470 | 2.87e-04 |
| MATR | 2024 | `M10-DoubleOff` | 0.00965 | 0.01023 | 0.01664 | 0.01928 | 0.01124 | 0.000478 | 0.000487 | 1.92e-04 |
| MATR | 1234 | `M10-NoVoltageLoss` | 0.00814 | 0.00791 | 0.01546 | 0.01630 | 0.00852 | 0.000409 | 0.000406 | 7.10e-04 |
| MATR | 1234 | `M10-DoubleOff` | 0.00588 | 0.00625 | 0.01079 | 0.01273 | 0.00689 | 0.000291 | 0.000297 | 3.64e-04 |

- 两个无电压损失 checkpoint 家族的局部耦合整体较弱（`±0.05` Native SOH 扰动引起的 Change 均值偏移仅 `0.00029–0.00112` Native SOH），但注意 **`ISU_ILCC s1234 M10-DoubleOff`**（训练达 4000 步）的 `tail` P95/Max `|J_a(t)|` 升至 **`0.05195 / 0.06050`**（明显高于历史 R4 M10 的 `~0.024`），提示长步数训练中 Query Head 的 Anchor 条件耦合存在温和放大可能，印证了正式 P1-B1 持续监控 `Sa_10/Sa_01` 的必要性。

---

## 2. P1-B-Preflight 硬验收结果（5.1–5.5）

### 2.1 退化等价性（`P1B_PREFLIGHT_EQUIVALENCE.csv`）—— **8/8 PASS**

- `Route-11` vs `M10-NoVoltageLoss`、`Route-00` vs `M10-DoubleOff` 覆盖双折 × 双种子全部 8 组：
  - 参数量均为 **`101,459`**，`state_dict` 键与初始权重 SHA 完全一致。
  - `K40/K60/K80/K100` 全前缀 Anchor/Query 最大绝对差精确为 **`0.0`**，所有有效 loss 最大差精确为 **`0.0`**。
  - 参数级梯度 `None`/`Zero`/`Active` 语义 100% 一致；梯度最大差 `Route-00` 为 `0.0`，`Route-11` `<= 5.68e-14`；AdamW 单步更新后参数最大差 `<= 4.66e-10`，优化器状态（`exp_avg`/`exp_avg_sq`/`step`）键完全一致且最大差 `<= 1.78e-15`。

### 2.2 反馈路径隔离（`P1B_PREFLIGHT_PERTURBATION.csv`、`P1B_PREFLIGHT_GRADIENT.csv`）—— **全部 PASS**

- **显式扰动审计（16/16 PASS）**：固定 `tau`（`tau_max_abs_diff = 0.0`）并显式扰动 `R/G/mode_logits/gamma_logit`（观测器 `V_prior` 变化 `0.0135–0.0647 V`）：
  - `Route-11`：Anchor 变化 `3.56e-7–2.12e-6`、直接 Change `D1` 变化 `2.98e-8–1.64e-7`（双响应）。
  - `Route-00`：Anchor 变化 **`0.0`**、直接 Change `D0` 变化 **`0.0`**（双不变）。
  - `Route-10`：Anchor 变化 `3.56e-7–2.12e-6`（响应）、直接 Change `D0` 变化精确 **`0.0`**（严格不变；由 `(a1+D0)-a1` 反算的 FP32 减法舍入仅 `1.86e-9–1.49e-8`，属 ≤1 ULP 浮点舍入）。
  - `Route-01`：Anchor 变化精确 **`0.0`**（严格不变）、直接 Change `D1` 变化 `2.05e-8–1.55e-7`（响应）。
  - 全部 16 组均满足 `D_j(0) == 0.0` 且 `|y_ij(0) - a_i| <= 7.45e-9`（`Route-10`/`Route-01` 精确 `0.0`）。
- **子路径梯度审计（536/536 PASS，0 失败）**：
  - 经 `tau -> z_open` 的合法路径（`generated_tau`、`param_fc1.weight`、`param_fc2.weight[0]`）在全部四臂与子路径上均保持 `ACTIVE_NONZERO`。
  - 闭环反馈槽（`generated_R/G`、`param_fc2[1:5]`、`mode_logits`、`gamma_logit`、`point_encoder.w[:,5:11]`、`record_proj.w[:,478:488]`）：`Route-10` 在 `anchor_subpath` 全部 `ACTIVE_NONZERO`、在 `change_subpath` 全部 `STRUCTURAL_NONE`/`CONNECTED_EXACT_ZERO`；`Route-01` 严格镜像相反；且联合 `L_SOH` 合法保留经活跃子路径传入观测器的梯度。
  - 双视图内生 Anchor 条件梯度核验：`Route-10` 中 `a0` 与 `Route-01` 中 `a1` 在 `change_subpath` 上均为 `ACTIVE_NONZERO`，确认未新增 `detach`。

### 2.3 前缀复用与因果不变性（`P1B_PREFLIGHT_PREFIX.csv`）—— **24/24 PASS**

- 四臂 × 双折 × `K40/K60/K80` 共 24 组全部通过：
  - 每 microbatch 中 Module 1 闭环观测器调用计数精确为 **`1`**（`param_gen_calls = 1`），其中 `Route-11/00` 单视图 `point_encoder/record_proj` 各调用 1 次，`Route-10/01` 双视图各调用 2 次。
  - `K100` 切片复用 vs 直接短前缀前向：`K60/K80` 最大差精确 **`0.0`**，`K40` 最大差 `<= 2.98e-8`。
  - 修改 `cutoff` 之后输入（records `[K..99]` 加 `+7.5`）后，全部 24 组的 `anchor` 与 `queries` 泄漏差精确为 **`0.0`**。

### 2.4 服务器单卡性能验收（`P1B_PREFLIGHT_RUNTIME.csv`）—— **4/4 PASS**

在单张空闲 NVIDIA RTX A6000（48 GB）上对四臂依次执行 **20 步预热 + 100 步正式 CUDA 同步计时**（完整 `effective_batch=32, microbatch=8`，K100 + 轮换 K40/60/80，backward + grad clip + AdamW step，`lambda_V=0`）：

| 臂名 | 单步 Mean (ms) | P50 (ms) | P95 (ms) | H2D (ms) | 计算 (ms) | Obs / PE / RP / M2 / Anc / Qry 前向 (ms/step) | 单步调用次数 (Obs/PE/RP/M2/Anc/Qry) | 峰值显存 Alloc / Res (MB) | 相对 Route-11 | 相对 Route-00 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `Route-11` | 397.44 | 420.37 | 431.10 | 28.06 | 369.33 | 106.55 / 5.90 / 0.40 / 13.70 / 0.73 / 2.11 | 4 / 4 / 4 / 8 / 8 / 16 | 435.23 / 510.0 | 1.000× | 1.409× |
| `Route-00` | 282.02 | 297.06 | 319.90 | 27.69 | 254.28 | 106.11 / 5.91 / 0.39 / 13.59 / 0.74 / 2.11 | 4 / 4 / 4 / 8 / 8 / 16 | 461.06 / 632.0 | 0.710× | 1.000× |
| **`Route-10`** | **477.91** | 505.41 | 522.80 | 30.07 | 447.79 | 107.04 / 11.85 / 0.77 / 27.30 / 1.46 / 2.16 | **4** / 8 / 8 / 16 / 16 / 16 | **574.11 / 768.0** | **1.202×** | 1.695× |
| **`Route-01`** | **476.92** | 502.00 | 533.43 | 30.22 | 446.65 | 111.42 / 11.89 / 0.77 / 26.80 / 1.53 / 2.10 | **4** / 8 / 8 / 16 / 16 / 16 | **561.99 / 778.0** | **1.200×** | 1.691× |

- 单次 Module 1 观测器复用显著降低了双视图开销：观测器前向耗时保持与单视图一致（`~107–111 ms/step`，每步 4 次），双视图总单步耗时仅比 `Route-11` 增加 **~20%**（`~477 ms/step`），峰值显存仅 **562–574 MB**（占 48 GB A6000 的 `< 1.2%`），零 OOM、零非有限值。预计后续 P1-B1 单单元（2500–3200 步）耗时约 `20–25 min`，4 卡并行完成 8 个新增正式单元约需 `45–50 min`，完全满足服务器资源预算。

### 2.5 100 步冒烟与隐式 Anchor 漂移监控（`P1B_PREFLIGHT_DRIFT.csv`）—— **PASS（全有限、零发散）**

全部 8 组冒烟测试（`Route-10 / Route-01 × ISU_ILCC / MATR × 2024 / 1234`，原生 SOH 尺度，临时权重已丢弃）：

| Fold | Seed | Arm | Step 0 → 100 `val_point_MAPE` (%) | Step 100 `G_view` | Step 100 `E0` | Step 100 `E1` | Step 100 `Sa` 点均值 (`Sa_10`/`Sa_01`) | Step 100 `Sa` 最大值 | `max_grad_norm` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ISU_ILCC | 2024 | `Route-10` | 13.619 → 6.851 | 0.00102 | 0.05387 | 0.05342 | 2.96e-07 | 1.73e-06 | 4.41 |
| ISU_ILCC | 2024 | `Route-01` | 13.619 → 6.877 | 0.00005 | 0.05390 | 0.05394 | 8.90e-09 | 1.13e-07 | 4.41 |
| ISU_ILCC | 1234 | `Route-10` | 16.496 → 6.681 | 0.00450 | 0.05311 | 0.05204 | 1.59e-06 | 1.53e-05 | 4.90 |
| ISU_ILCC | 1234 | `Route-01` | 16.496 → 6.832 | 0.00055 | 0.05331 | 0.05299 | 1.89e-07 | 1.85e-06 | 4.90 |
| MATR | 2024 | `Route-10` | 12.547 → 6.971 | 0.00085 | 0.06048 | 0.06003 | 4.30e-07 | 2.41e-06 | 4.25 |
| MATR | 2024 | `Route-01` | 12.547 → 6.983 | 0.00003 | 0.06052 | 0.06052 | 2.86e-08 | 1.07e-07 | 4.24 |
| MATR | 1234 | `Route-10` | 15.477 → 7.523 | 0.00412 | 0.05952 | 0.05687 | 1.49e-06 | 1.01e-05 | 4.96 |
| MATR | 1234 | `Route-01` | 15.477 → 7.518 | 0.00064 | 0.05972 | 0.05926 | 2.35e-07 | 1.92e-06 | 4.96 |

- 在 100 步内，所有 8 组均平稳收敛且无任何数值异常；`Route-10` 的 `G_view`（`0.00085–0.00450` Native SOH）大于 `Route-01`（`0.00003–0.00064`），但经 `FutureReadoutHead` 传导至 Change 的功能性敏感度 `Sa_10` / `Sa_01` 仍处于 `1e-8–1.6e-6` Native SOH 极微弱量级（最大值 `<= 1.53e-5`）。

---

## 3. 尚未解决的风险与下一阶段边界

1. **P1-B0 离线负结果风险**：`source-val` 上 `Offline-10` 虽具备组件级互补，但因跨 checkpoint Cross-Term 衰减，其净轨迹 MAPE 差于 `Offline-11`。共享权重端到端训练的 `Route-10` 能否通过联合优化重建负交叉项或降低目标域 MATR/ISU 分歧，只能由正式 P1-B1 检验，不可提前假定有效。
2. **长步数隐式 Anchor 漂移风险**：100 步冒烟**不能**证明 2500–4000 步长程训练中隐式 Anchor（`Route-10` 的 `a0`、`Route-01` 的 `a1`）不会发生持续漂移，且 P1-B0 已观察到 4000 步训练的 `ISU_ILCC s1234 M10-DoubleOff` 其 `tail |J_a(t)|` 升至 `0.0605`。正式 P1-B1 必须在每个 `VALIDATE_EVERY = 100` 验证点持续记录 `G_view / E0 / E1 / Sa_10 / Sa_01`。
3. **跨目标域异质性与历史目标曝光**：`ISU_ILCC` 与 `MATR` 此前在 R4/P0/P1-A 中已有历史曝光，正式 P1-B1（若后续立项执行：`Route-10 / Route-01 × ISU_ILCC / MATR × 2024 / 1234`，共 8 个新增单元，复用已有 `NoVoltageLoss`/`DoubleOff` 作为 `Route-11`/`Route-00`）仍属开发阶段受控机制验证，须待十域 P3 再作无曝光外推结论。
