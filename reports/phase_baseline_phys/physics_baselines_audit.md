# 物理信息电池退化基线源码审计与协议适配评估报告（Phase Baseline-Phys）

> **审计红线**：先审源码再定方案；严禁编造伪适配版本或使用未经同行评审的预印本（arXiv-only）；严格遵守统一协议（`BatteryLife V10`、`Liion_split_seed2024`、`Train_578 → VAL_183`、`S ∈ {10, 25, 50, 100}`、`seed ∈ {42, 2024}`、全 5000 圈未来轨迹预测、`Test_171` 绝对封存零访问 `test_accessed: false`）。

---

## 一、导师指定三项基线逐行源码审计结论

| 基线模型 | 发表期刊/会议 | 官方开源定位与版本哈希 | 协议适配裁决 | 核心原因与适配口径 |
| :--- | :--- | :--- | :--- | :--- |
| **`HybridPred`** | *Transactions on Machine Learning Research (TMLR)*, 2025 | `github.com/nathan99sun/HybridPred`<br>commit `e6dc239a50995b7dd494ef34095106d4a5b8e738` | **完全可适配（已复现 `HybridPred-Traj`）** | 完整保留官方 `AttentionModel`（`W_q/W_k/W_v/W_b` + `skip_connect=1`）、幂律物理容量衰减方程 $Q_{\mathrm{loss}}(t)=e^a(t/T_0)^b+\gamma$ 及官方两阶段训练范式（Stage 1 仅在 `Train_578` 上最小二乘拟合 $(a^*,b^*)$ 并以 `weighted_MSELoss` 预训练；Stage 2 直接通过闭式物理曲线端到端微调未来有效轨迹 MSE）。 |
| **`iMOE`** | *Nature Communications*, Vol. 17, Art. 2549, Feb. 2026<br>(DOI: `10.1038/s41467-026-69369-1`) | 原 GitHub 仓库已下线/私有；已获取官方开放归档 Zenodo v1.2.0<br>DOI `10.5281/zenodo.23296001`<br>ZIP SHA256 `b9ef3788246e9101...` | **有条件适配（已复现 `iMOE-Traj`，同步书面披露 4 项协议差异）** | 完整保留官方 `iMOE/models/iMOE.py`（60 行）全部核心结构：5 路线性专家 `capacity_fc` + 含噪 Top-$k$ 指数/对数门控 `decompostion_tp` + `cv_squared` 负载均衡损失 + 双向 `BiLSTM(4, 64)`。针对多化学体系电压窗差异、部分数据集缺失静置松弛段（`HUST` 0.0%、`ISU_ILCC` 9.9%）及早期 5000 圈长视距任务，采用严格无泄露的因果适配（详见第 1.2 节）。 |
| **`SEI-DCN`** | *Applied Energy*, Vol. 384, 125314, 2025 | `github.com/pimlphm/PIML-benchmark-architecture`<br>commit `8eeacaa53b9d91dcc2aad8765093129bfe25032e` | **`SEI_DCN_PROTOCOL_GAP`（不可保真适配，按红线跳过训练）** | 存在任务范式冲突（滑动窗标量 RUL 回归 vs 早期 5000 圈轨迹）、缺失必需模态（2500 点连续圈内温度波形 `T(t)` 在 BatteryLife V10 多域缺失），且官方唯一源码 `PIML (SEI-informe DCN).py` 存在 **3 处实质性实现缺陷**导致物理层在源码中既不依赖电流 $I$ 也不依赖温度 $T$（详见第 1.3 节逐行取证）。 |

---

### 1.1 `HybridPred`（*TMLR* 2025）源码核查与无泄露适配细节

- **核查源码**：`source/Physics/Self-attention model.ipynb`（提取 839 行代码）及 `Data/features5.csv`、`README.md`。
- **原版结构与物理机理**：
  1. 拟合闭式幂律物理方程 $Q_{\mathrm{loss}}(t) = e^{a} t^{b} + \gamma$；
  2. 使用 `AttentionModel`（`Self-attention model.ipynb:L155–223`）对早期循环统计特征执行缩放点积自注意力（`W_q, W_k, W_v, W_b`，`skip_connect=1`），均值池化输出 2 维参数 $(a, b)$；
  3. 两阶段训练：Stage 1 通过 `weighted_MSELoss`（权重 `[1/32, 1]`）回归离线拟合的 $(a^*, b^*)$；Stage 2 深拷贝模型并用小学习率端到端微调。
- **严格协议适配（`HybridPred-Traj`）**：
  1. **数值等价尺度化与精确锚定**：定义 $T_0 = 1000$，使用代数恒等形式 $Q_{\mathrm{loss}}(t) = e^{a}(t/T_0)^{b} + \gamma$（等价于原版 $a' = a - b\ln 1000$，消除 float32 下 $a\approx -30$ 的病态尺度），并在观测截断点 $S$ 严格锚定认证初值 $a_S$：
     $$\Delta\widehat{\mathrm{SOH}}(S+h) = -e^{\hat{a}}\!\left[\left(\frac{S+h}{T_0}\right)^{\hat{b}} - \left(\frac{S}{T_0}\right)^{\hat{b}}\right], \quad \hat{a}\in[-8, 1.5],\;\hat{b}\in[0.2, 5.5]$$
  2. **严格因果早期特征（`49` 维特征 Token）**：严格仅由循环 $c \le S$ 提取放电电压曲线差分 $\Delta V(q)$ 统计矩（logVar/logMin/mean/skew/kurt，对应原版 $\Delta Q(V)$ 统计特征）、早期 SOH 衰减动力学 `soh_dyn (22)`、早圈电化学特征 `pinn16 + [a_S, S/100]` 及静态工况 `static (4)`，标准化器与 Stage 1 最小二乘参数 $(a^*, b^*)$ **100% 仅在 `Train_578` 上拟合**（天然兼容全部 101 颗右删失训练电芯，零未来 EOL 依赖）。
  3. **Stage 2 轨迹微调**：将原版依赖单细胞真实寿命的标量 RUL 损失替换为 `Train_578` 有效未来观测上的电芯等权轨迹 MSE，直接对齐全寿命退化轨迹预测任务。

---

### 1.2 `iMOE`（*Nature Communications* 2026）源码核查与协议差异披露

- **源码获取与溯源**：原论文声明的 GitHub 链接 `terencetaothucb/Prediction-of-second-life-battery-degradation-trajectory-using-iMOE` 目前返回 `Repository not found`；我们通过论文 Data/Code Availability 追溯并下载了作者正式归档的开放获取 **Zenodo v1.2.0 发布包**（DOI: `10.5281/zenodo.23296001`，文件 `terencetaothucb-Prediction-of-second-life-battery-degradation-trajectory-using-iMOE-9770136.zip`，`74,760,302` 字节，SHA256 `b9ef3788246e9101c7cdb5a734f8c7b4826871cbb73304be586f85fdc995528b`）。
- **核查源码**：`iMOE/models/iMOE.py`（60 行）、`iMOE/dataloader.py`（996 行）、`iMOE/exp/exp_forecasting.py`（238 行）、`iMOE/run.py`（103 行）。
- **原版与本协议的 4 项结构性差异（必须如实记录）**：
  1. **硬编码三元锂固定电压窗（`dataloader.py:L49–50, L167–168`）**：原版将充电容量增量曲线 `Capacity_Increment` 硬编码插值在 `[3.6, 4.15] V`（`UL-NCA/NCM/TPSL`）或 `[3.6, 4.1] V`（`LSD`）。而 `BatteryLife V10` 同时包含 LFP（工作电压 `2.5–3.65 V`，如 `MATR/HUST/SNL`）与 NCM/NCA/LCO（`2.7–4.2 V`），硬套 `[3.6, 4.15] V` 会使全部 LFP 电池的充电曲线失真/归零。
  2. **静置电压松弛特征在多数据集缺失（`dataloader.py:L23, L74–81`）**：实测 `Train_578` 前 100 圈的真实静置段覆盖率显示：**`HUST` 为 `0.0%`（零静置点），`ISU_ILCC` 仅为 `9.9%`**。原版代码已在 `BatteryDataset1`（`TPSL` 数据集，`dataloader.py:L135–239`、`iMOE.py:L14`）中提供不含 `Relaxation_Voltage` 的 6 维回退路径。
  3. **滑动短视距（`pred_len=50`）与未来逐圈工况输入（`dataloader.py:L110, L118–120`）**：原版在单化学体系、单工况下沿全生命周期滑动预测未来 50 圈，并将窗口内每圈 `(Charge_Current, Discharge_Current, Temperature)[idx:idx+50]` 送入双向 LSTM；而本协议要求仅看前 `S ∈ {10, 25, 50, 100}` 圈单次外推 5000 圈且禁止使用未来观测。
- **保真因果适配（`iMOE-Traj`）**：
  - 完整保留 `iMOE/models/iMOE.py` 的全部模块与默认超参：`num_experts=5` 并行线性专家 `capacity_fc`、`top_k=2`、`alpha=10.0`、含噪门控 `w_noise`、`decompostion_tp` 指数/对数重塑、`cv_squared` 负载均衡损失、`BiLSTM(input_size=4, hidden_size=64, bidirectional=True)` 与 `Linear(128, 1)`；
  - 适配口径：采用每颗电池自身因果充电电压区间的 50 点 `Q(V)` 曲线；融合 6 维 `Q(V)` 统计 + 6 维掩码静置松弛统计（无静置段时置零并附 `has_rest` 指示位）+ `[a_S, S/100]`（15 维）；将严格因果的恒定工况 `[charge_C, discharge_C, T_static]` 广播至认证 36 节点 B3 网格解码未来 5000 圈（总参数量 `45,896`，与原版量级完全一致）。

---

### 1.3 `SEI-DCN`（*Applied Energy* 2025）逐行源码取证与 `SEI_DCN_PROTOCOL_GAP` 裁决

- **核查源码**：`github.com/pimlphm/PIML-benchmark-architecture`（commit `8eeacaa53b9d91dcc2aad8765093129bfe25032e`）下的 `README.md` 与唯一代码文件 `PIML (SEI-informe DCN).py`（1,159 行，TensorFlow/Keras Colab 导出脚本）。
- **不可保真适配的 3 项硬冲突（逐行定位）**：
  1. **任务与数据范式根本冲突（全生命周期 2500 点滑动窗标量 RUL vs 早期 `S→5000` 完整轨迹）**：
     - 源码 `L75–93, L110–113, L494–497, L536–539, L587–594` 接收长度为 `2500` 的单条连续采样滑窗 `[I, T, V, t]`，经 5 层扩张因果卷积（`dilation=[1,2,4,8,16]`）后直接 `Flatten`（`2500 × 64 = 160,000` 维）接全连接层输出**单个非负标量 RUL**（`Dense(1, activation='relu')`）。
     - 若强行替换掉整个 `Flatten(160000)->Dense(1)` RUL 回归头并外挂多圈聚合器与 36 节点轨迹解码器，已实质重写模型而非官方 `SEI-DCN`；且 `Train_578` 含 101 颗右删失电芯，无真实标量 RUL 标签。
  2. **核心物理支路必需的连续圈内温度波形 `T(t)` 在 BatteryLife V10 缺失**：
     - `SEIgrowthmodel2`（`L509, L515`）要求输入长度为 `2500` 的逐点实时表面温度序列 `input_layer_temperature`（MIT-Stanford 单一快充数据集特有通道）。而在跨 10 域的 `BatteryLife V10` 中，多个数据集仅记录静态环境箱设定温度（且存在缺失），不具备连续圈内温度波形 `T(t)`。
  3. **官方发布源码的物理层 `SEIgrowthmodel2` 存在 3 处实质性实现 Bug（逐行实证）**：
     - **Bug 1（可训练物理权重被覆盖为常量）**：`L356–360` 创建可训练参数 `self.Kcrd_bias`（shape `(64,)`），但 `L374–377` 立即用 `trainable=False` 的标量常量 `1.0` 覆盖同名属性 `self.Kcrd_bias`；
     - **Bug 2（Arrhenius 温度项数值溢出且完全未被使用）**：`L430` 计算 `exp_term = tf.math.exp(self.alpha_bias * self.nn_bias ** self.F_bias / (self.R_bias * inputs_in_celsius + epsilon))`，其中 `nn0 = 20.0, F0 = 9.6485`（`20^9.6485 ≈ 3.5 × 10^12`，直接溢出 float32 为 `+inf`），且变量 `exp_term` 在后续代码中**从未被任何一行引用**，温度输入 `T(t)` 对输出贡献恒为零；
     - **Bug 3（除法被乘法覆盖导致电流 $I$ 代数消去）**：`L437` 写完 `dsdt = numerator * tf.math.reciprocal_no_nan(denominator + 0.1)` 后，`L438` 立即无条件覆盖为 `dsdt = numerator * denominator`！代入 `L434–435` 定义的 `numerator ∝ I` 与 `denominator ∝ I^{-1} · Q_sei^{Jf}`，两者相乘直接使电流 $I$ 精确抵消（$I \cdot I^{-1} = 1$）。叠加 `L520–521` 的 `Dense(1, activation='relu', kernel_initializer=Zeros())`（全零初始化接 ReLU 存在零梯度死区风险），官方代码中的 SEI 物理支路既不依赖温度 $T$，也不依赖电流 $I$。

- **裁决**：记录为 **`SEI_DCN_PROTOCOL_GAP`**，严格按先审后训纪律跳过训练，绝不手写魔改“伪 `SEI-DCN`”充数。

---

## 二、权威同行评审物理信息基线补充调研（严格排除预印本）

为在**完全相同的早期全寿命轨迹协议**下建立涵盖多种物理建模范式的高权威基线对照，我们对 2023–2026 年发表于权威同行评审期刊/会议（**零 arXiv-only / 零预印本**）且具备官方公开 PyTorch/TF 源码的电池物理信息模型进行了系统筛选与源码审计：

| 候选模型 | 权威发表期刊（同行评审） | 官方源码与提交哈希 | 物理范式 | 适配裁决与原因 |
| :--- | :--- | :--- | :--- | :--- |
| **`Verhulst-PINN`** | ***IEEE Transactions on Intelligent Vehicles***, Vol. 9, No. 1, pp. 2276–2289, Jan. 2024<br>(DOI: `10.1109/TIV.2023.3315548`) | `github.com/WenPengfei0823/PINN-Battery-Prognostics`<br>commit `1892a617` | **显式半物理 Verhulst 退化 ODE** $\frac{\partial \mathrm{PCL}}{\partial t}=r(\mathrm{PCL}-C)(1-\frac{\mathrm{PCL}-C}{K-C})$ + 二阶残差导数 $F_t$ + 同方差不确定性自适应加权 `AdpBal` | **高度适配 → 已纳入正式复现（`Verhulst-PINN-Traj`）** |
| **`DeepHPM-PINN`** | ***IEEE Transactions on Intelligent Vehicles***, Vol. 9, No. 1, pp. 2276–2289, Jan. 2024<br>(DOI: `10.1109/TIV.2023.3315548`) | `github.com/WenPengfei0823/PINN-Battery-Prognostics`<br>commit `1892a617` | **深度隐藏物理 PDE 发现（DeepHPM）** `dynamicalNN(s, t, U, U_s)` + 二阶残差导数 $F_t$ + 自适应加权 `AdpBal` | **高度适配 → 已纳入正式复现（`DeepHPM-PINN-Traj`）** |
| **`PGKAN`** | ***Journal of Energy Storage***, Vol. 182, 124768, 2026<br>(DOI: `10.1016/j.est.2026.124768`) | `github.com/USTC-AI4EEE/PGKAN`<br>commit `ab77ef14` | **物理引导 Kolmogorov–Arnold 网络（`efficient_KAN` B-样条）** + 稀疏多项式符号 PDE 发现 $\Phi(u,u_x,x,t)\lambda_w$（L1 稀疏）+ 退化感知指数加权（DS） | **高度适配 → 已纳入正式复现（`PGKAN-Traj`）** |
| **`PINN4SOH`**（已复现） | ***Nature Communications***, Vol. 15, Art. 4332, 2024 | `github.com/wang-fujin/PINN4SOH`<br>commit `cc3cc505` | 双 Sin-MLP 网络 + 神经 PDE $F(e_S, h, u, u_e, u_h)$ + 容许恢复单调约束 | **已完成认证复现（`PINN4SOH-Traj`，复用核验 SHA256）** |
| `ChemProc-DomainAdapt` | *Energy & Environmental Science*, Vol. 18, pp. 1544+, 2025 (DOI: `10.1039/d4ee03839h`) | `github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference` (`64d97571`) | Arrhenius 化学过程温度迁移 MLP | **排除（协议冲突）**：核心 `DomainAdaptModel` 依赖目标温度域带标签引导样本，违反本协议零目标域微调与跨老化条件无泄露约束。 |
| `Hybrid-Bayesian-PINN` | *Scientific Reports* (Springer Nature), Vol. 13, 13856, 2023 (DOI: `10.1038/s41598-023-33018-0`) | `github.com/nasa/Li-ion-Battery-Prognosis-Based-on-Hybrid-Bayesian-PINN` (`418d800a`) | 单圈放电电压 ECM/ODE RNN 仿真 + 逐电芯贝叶斯在线标定 | **排除（任务不匹配）**：面向单圈放电电压仿真 $I(t)\to V(t)$ 及目标电芯逐圈观测的在线贝叶斯更新，非零微调跨多域早期 5000 圈轨迹预测。 |
| `BattNN` | *IEEE Trans. Neural Networks and Learning Systems (TNNLS)*, 2023 | `github.com/wang-fujin/BattNN` (`309fce56`) | 单圈放电电化学/等效电路混合 ODE 仿真器 | **排除（任务不匹配）**：输入单圈电流曲线输出单圈端电压 $V(t)$，不涉及跨圈容量衰减轨迹建模。 |
| `MAGNet`（前期已审） | *Energy Storage Materials*, 103725, 2024 | `github.com/Ruifeng-Tan/MAGNet` | 滑动窗口域泛化 Informer + 真实 EOL 距离 TDDG 损失 | **前期已记录为 `MAGNET_PROTOCOL_GAP`**（详见 `reports/phase_baseline_final/magnet_pgtl_feasibility_audit.md`）。 |

---

## 三、最终物理信息基线完整覆盖矩阵（7 大权威范式，全部 0 预印本）

结合前期已认证复现的 `PINN4SOH-Traj`（*Nature Comms* 2024）与 `PG-LSTM`，本轮新增复现 **5 个权威同行评审物理信息基线**（双种子 `seed ∈ {42, 2024}`，共 10 次正式训练），构成覆盖 **7 种互补物理范式** 的严格公平对标基准：

1. **神经 PDE 约束 PINN（Sin-MLP）**：`PINN4SOH-Traj`（*Nature Communications*, 2024）
2. **显式半物理 Verhulst ODE + 二阶 $F_t$ + 不确定性自适应加权**：`Verhulst-PINN-Traj`（*IEEE TIV*, 2024）
3. **深度隐藏物理 PDE 发现 + 二阶 $F_t$ + 不确定性自适应加权**：`DeepHPM-PINN-Traj`（*IEEE TIV*, 2024）
4. **物理引导 B-样条 KAN + 稀疏符号多项式 PDE 发现 + 退化感知加权**：`PGKAN-Traj`（*Journal of Energy Storage*, 2026）
5. **自注意力参数辨识 + 闭式幂律物理衰退方程（两阶段训练）**：`HybridPred-Traj`（*TMLR*, 2025）
6. **电化学特征含噪 Top-$k$ 混合专家 + 工况驱动双向循环解码**：`iMOE-Traj`（*Nature Communications*, 2026）
7. **单调与平滑物理约束循环网络**：`PG-LSTM`（Implemented Baseline）
