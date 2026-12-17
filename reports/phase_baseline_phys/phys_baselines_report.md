# Phase Baseline-Phys：权威物理信息电池退化基线统一复现与对标审计报告

> **统一协议与红线回执**
> - **数据划分与标签**：`BatteryLife V10` 官方跨老化工况划分 `Liion_split_seed2024`（`Train_578 → VAL_183`，覆盖 7 个验证域：`CALCE, HUST, ISU_ILCC, MATR, SNL, Stanford_2, Tongji`）；所有标准化器、物理曲线离线最小二乘拟合与阈值严格仅在 `Train_578` 上拟合。
> - **封存与因果纪律**：`Test_171` 全程零加载、零索引、零评估（所有训练日志与总回执均显式记录 `test_accessed: false`）；全部 5 个新增基线双种子训练前后均通过严格 `c > S` 未来扰动因果硬断言（`causal_max_diff = 0.00e+00`）与物理支路非零有限梯度门禁。
> - **严格无预印本准则**：本轮新增及调研纳入的全部物理信息基线均来自 **权威同行评审期刊/会议（零 arXiv-only 预印本）** 且具备可核验的官方公开源码/Zenodo 归档哈希。
> - **主模型冻结复核**：`ElectroSSM (176K)`（`176,042` 训练参数 / `170,788` 推理参数）严格只读复用 `phase_electrossm_lite` 认证预测 `.npz` 并核验 SHA256，精确复现 `Cell Change MSE = 0.0005733`、`Point MAPE = 1.8820%`、`MacroDS MSE = 0.0005115`（且采用固定 60 epochs、零 VAL 早停选模；全部外部基线允许 VAL 早停选模，对比口径对 `ElectroSSM` 更保守）。
> - **导师指定基线源码审计专报**：详见 [physics_baselines_audit.md](physics_baselines_audit.md)（逐行取证 `HybridPred`、`iMOE`、`SEI-DCN` 及权威期刊候选调研）。

---

## 一、导师指定基线与权威同行评审物理信息基线处置总览

| 基线 | 发表期刊/会议（同行评审） | 官方代码溯源 | 本轮处置 |
| :--- | :--- | :--- | :--- |
| **`HybridPred-Traj`**（导师指定） | *TMLR* (2025) | `nathan99sun/HybridPred` (`e6dc239a`) | **正式双种子复现**：保留官方 `AttentionModel` + 幂律方程 $e^a(t/T_0)^b$ + 两阶段训练。 |
| **`iMOE-Traj`**（导师指定） | *Nature Communications* (Vol. 17, 2549, Feb. 2026) | Zenodo v1.2.0 (`10.5281/zenodo.23296001`, ZIP SHA256 `b9ef3788...`) | **正式双种子复现（并披露 4 项协议适配）**：保留官方 5 专家 `capacity_fc` + 含噪 Top-$k$ `decompostion_tp` + `cv_squared` + `BiLSTM(4, 64)`。 |
| **`SEI-DCN`**（导师指定） | *Applied Energy* (Vol. 384, 125314, 2025) | `pimlphm/PIML-benchmark-architecture` (`8eeacaa5`) | **`SEI_DCN_PROTOCOL_GAP`（跳过训练）**：滑动窗标量 RUL 任务冲突 + BatteryLife V10 缺连续圈内 `T(t)` 波形 + 官方代码存在 3 处实质性 Bug（L356/L374、L430、L437–438 导致物理层既不依赖 $T$ 也不依赖 $I$）。 |
| **`PGKAN-Traj`**（权威补充） | *Journal of Energy Storage* (Vol. 182, 124768, 2026) | `USTC-AI4EEE/PGKAN` (`ab77ef14`) | **正式双种子复现**：保留官方 B-样条 `efficient_KAN` + 81 项稀疏多项式 PDE 发现 ($\Phi\lambda_w$, L1) + 退化感知指数加权 (DS)。 |
| **`DeepHPM-PINN-Traj`**（权威补充） | *IEEE Trans. Intelligent Vehicles* (Vol. 9, 2024) | `WenPengfei0823/PINN-Battery-Prognostics` (`1892a617`) | **正式双种子复现**：保留官方隐藏物理 `dynamicalNN` + 二阶残差导数 $F_t$ + 同方差不确定性自适应加权 `AdpBal`。 |
| **`Verhulst-PINN-Traj`**（权威补充） | *IEEE Trans. Intelligent Vehicles* (Vol. 9, 2024) | `WenPengfei0823/PINN-Battery-Prognostics` (`1892a617`) | **正式双种子复现**：保留官方显式 Verhulst 退化 ODE（严格对齐 `PCL = 1 - SOH` 物理符号）+ $F_t$ + `AdpBal`。 |
| **`PINN4SOH-Traj`**（前期复用） | *Nature Communications* (Vol. 15, 4332, 2024) | `wang-fujin/PINN4SOH` (`cc3cc505`) | **只读复用并校验 SHA256**（精确复现 `0.0009964`）。 |
| **`PG-LSTM`**（前期复用） | Implemented Baseline | 仓库既有认证制品 | **只读复用并校验 SHA256**（精确复现 `0.0007385`）。 |

---

## 二、统一协议主对比表（`Train_578 → VAL_183`，`S ∈ {10, 25, 50, 100}`，`seed ∈ {42, 2024}`）

| 模型 | 权威发表期刊/来源 | 总参数 / 推理有效参数 | Cell Change MSE ↓ | Seed 42 / Seed 2024 | Point MAPE ↓ | MacroDS MSE ↓ | `ElectroSSM (176K)` 相对降误 | 7 域胜场 | 因果扰动最大差 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **`ElectroSSM (176K)`** | **Proposed (Frozen 176K)** | **176,042 / 170,788** | **0.0005733** | `0.0005700 / 0.0005767` | **1.8820%** | **0.0005115** | — | — | `0.0` |
| `PG-LSTM` | Implemented Baseline (Reused) | 295,554 / 295,554 | 0.0007385 | `0.0007451 / 0.0007318` | 2.1198% | 0.0006485 | **+22.36%** | 6/7 | `0.0` |
| **`PGKAN-Traj`** | ***Journal of Energy Storage* (2026)** | 41,241 / 41,160 | **0.0007443** | `0.0007425 / 0.0007460` | **1.9775%** | **0.0006812** | **+22.97%** | 6/7 | `0.0` |
| `PINN4SOH-Traj` | *Nature Communications* (2024) | 14,022 / 7,901 | 0.0009964 | `0.0010160 / 0.0009768` | 2.5145% | 0.0009648 | **+42.46%** | 7/7 | `0.0` |
| **`iMOE-Traj`** | ***Nature Communications* (2026)** | 45,254 / 45,254 | **0.0009993** | `0.0010139 / 0.0009847` | **2.6783%** | **0.0008797** | **+42.63%** | 7/7 | `0.0` |
| **`HybridPred-Traj`** | ***TMLR* (2025)** | 1,972 / 1,972 | **0.0010505** | `0.0010667 / 0.0010343` | **2.8758%** | **0.0009230** | **+45.42%** | 6/7 | `0.0` |
| **`DeepHPM-PINN-Traj`** | ***IEEE Trans. Intell. Veh.* (2024)** | 40,837 / 19,201 | **0.0013677** | `0.0013539 / 0.0013816` | **2.9198%** | **0.0012551** | **+58.08%** | 7/7 | `0.0` |
| **`Verhulst-PINN-Traj`** | ***IEEE Trans. Intell. Veh.* (2024)** | 19,207 / 19,201 | **0.0025457** | `0.0025411 / 0.0025503` | **4.7980%** | **0.0025273** | **+77.48%** | 7/7 | `0.0` |

> **关键观察**：`PGKAN-Traj`（*Journal of Energy Storage* 2026）以仅 `41.2K` 参数取得 `0.0007443` / `1.9775%` 的优异成绩，双种子方差极小（`|s42 - s2024| = 3.4e-6`），一举超越前期全部大数据量纯数据驱动基线（包括 `BatteryMFormer 0.0008362`、`CPTransformer 0.0008323`、`CPMLP 0.0008057`）以及 `PINN4SOH-Traj`、`iMOE-Traj`、`HybridPred-Traj`，成为全基准中最强的同行评审物理信息基线；即便如此，**`ElectroSSM (176K)` 仍全面且显著领先 `PGKAN-Traj`（`-22.97%` Cell MSE、`0.0005115 vs 0.0006812` MacroDS MSE、`6/7` 域胜出）**。

---

## 三、精确 `eq_cell_chg_mse` 配对 Cluster Bootstrap（10,000 次重采样，按 `aging_condition_id` 聚类）

| 对比组 | 基线 Cell MSE | `ElectroSSM (176K)` | 配对均差 ΔMSE | 相对改善 (%) | 95% 置信区间 | 95% 严格显著 | 正向重采样占比* | 单电芯改善率 |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `ElectroSSM (176K) vs PG-LSTM` | 0.0007385 | 0.0005733 | +0.0001651 | **+22.36%** | `[+12.88%, +31.75%]` | **是** | 100.00% | 67.21% |
| `ElectroSSM (176K) vs PGKAN-Traj` | 0.0007443 | 0.0005733 | +0.0001709 | **+22.97%** | `[+5.33%, +35.89%]` | **是** | 99.33% | 61.20% |
| `ElectroSSM (176K) vs PINN4SOH-Traj` | 0.0009964 | 0.0005733 | +0.0004231 | **+42.46%** | `[+33.78%, +50.55%]` | **是** | 100.00% | 84.70% |
| `ElectroSSM (176K) vs iMOE-Traj` | 0.0009993 | 0.0005733 | +0.0004259 | **+42.63%** | `[+28.33%, +53.75%]` | **是** | 100.00% | 85.79% |
| `ElectroSSM (176K) vs HybridPred-Traj` | 0.0010505 | 0.0005733 | +0.0004771 | **+45.42%** | `[+32.07%, +56.24%]` | **是** | 100.00% | 86.34% |
| `ElectroSSM (176K) vs DeepHPM-PINN-Traj` | 0.0013677 | 0.0005733 | +0.0007944 | **+58.08%** | `[+45.37%, +69.90%]` | **是** | 100.00% | 89.07% |
| `ElectroSSM (176K) vs Verhulst-PINN-Traj` | 0.0025457 | 0.0005733 | +0.0019724 | **+77.48%** | `[+71.24%, +82.40%]` | **是** | 100.00% | 97.81% |

*\*注：“正向重采样占比”为 10,000 次簇重采样中 `ElectroSSM` 误差更低的比例，不等同于频率派双侧 $p$ 值；统计显著性严格依据 95% 置信区间下界 `ci95_rel_lo_pct > 0` 判定——全部 **7/7** 对比组均严格显著。*

---

## 四、分前缀（`S ∈ {10, 25, 50, 100}`）与分域（7 域）详细表现

### 4.1 分观测前缀 `Cell Change MSE`（`ElectroSSM` 在全部 4 个前缀均居第 1）

| 模型 | `S = 10` | `S = 25` | `S = 50` | `S = 100` |
| :--- | ---: | ---: | ---: | ---: |
| **`ElectroSSM (176K)`** | **0.0006036** | **0.0005684** | **0.0005778** | **0.0005585** |
| `PG-LSTM` | 0.0007632 | 0.0007315 | 0.0007319 | 0.0007388 |
| `PGKAN-Traj` | 0.0008361 | 0.0007684 | 0.0007192 | 0.0006742 |
| `PINN4SOH-Traj` | 0.0010938 | 0.0010200 | 0.0009577 | 0.0009168 |
| `iMOE-Traj` | 0.0011248 | 0.0009831 | 0.0009175 | 0.0009530 |
| `HybridPred-Traj` | 0.0012308 | 0.0010738 | 0.0009656 | 0.0009462 |
| `DeepHPM-PINN-Traj` | 0.0014935 | 0.0014064 | 0.0013333 | 0.0012389 |
| `Verhulst-PINN-Traj` | 0.0027223 | 0.0026253 | 0.0025149 | 0.0023329 |

### 4.2 分来源域 `Cell Change MSE`（`VAL_183` 全部 7 域）

| 模型 | `CALCE` (4) | `HUST` (18) | `ISU_ILCC` (44) | `MATR` (36) | `SNL` (10) | `Stanford_2` (41) | `Tongji` (30) | MacroDS MSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ElectroSSM (176K)`** | 0.0004189 | 0.0007237 | 0.0009831 | **0.0003892** | **0.0002690** | **0.0005774** | **0.0002195** | **0.0005115** |
| `PG-LSTM` | 0.0005007 | 0.0008225 | **0.0009420** | 0.0006447 | 0.0003076 | 0.0009938 | 0.0003284 | 0.0006485 |
| `PGKAN-Traj` | 0.0006537 | **0.0007095** | 0.0012036 | 0.0006226 | 0.0004174 | 0.0005843 | 0.0005770 | 0.0006812 |
| `iMOE-Traj` | 0.0004676 | 0.0009352 | 0.0014711 | 0.0007810 | 0.0007194 | 0.0009647 | 0.0008190 | 0.0008797 |
| `HybridPred-Traj` | **0.0004129** | 0.0012850 | 0.0015040 | 0.0007487 | 0.0007794 | 0.0013278 | 0.0004029 | 0.0009230 |
| `PINN4SOH-Traj` | 0.0012379 | 0.0009162 | 0.0015963 | 0.0006894 | 0.0006802 | 0.0009133 | 0.0007200 | 0.0009648 |
| `DeepHPM-PINN-Traj` | 0.0011051 | 0.0010797 | 0.0020417 | 0.0007581 | 0.0008488 | 0.0011150 | 0.0018370 | 0.0012551 |
| `Verhulst-PINN-Traj` | 0.0016915 | 0.0061533 | 0.0028770 | 0.0014551 | 0.0013420 | 0.0027976 | 0.0013748 | 0.0025273 |

---

## 五、物理建模范式谱系分析（给论文 Discussion 的核心洞见）

在完全统一的 `BatteryLife V10` 多化学体系/跨工况基准下，7 类物理信息基线自然呈现出一条清晰的**“物理约束刚性 vs 表征粒度”谱系**：

1. **强全局显式 ODE 约束导致跨体系欠拟合（`Verhulst-PINN-Traj`: `0.0025457`）**：
   - 将跨 10 域、不同化学体系与加速老化拐点的全部电芯强制绑定到共享的 3 参数 Verhulst 方程 $(r, K, C)$，在长寿/陡拐点域（尤其是 `HUST: 0.0061533`）出现严重结构性欠拟合。
2. **全局闭式幂律曲线与单圈 MoE 路由受限于摘要输入粒度（`HybridPred-Traj`: `0.0010505`、`iMOE-Traj`: `0.0009993`）**：
   - `HybridPred-Traj` 的幂律方程在 `Train_578` 离线拟合中位 $R^2$ 高达 `0.9817`，在曲线平滑域（`CALCE: 0.0004129`, `Tongji: 0.0004029`）表现不俗，但仅用 2 维参数 $(a, b)$ 难以兼顾跨工况拐点定位（`Stanford_2: 0.0013278`, `ISU_ILCC: 0.0015040`）。
   - `iMOE-Traj` 的 5 路专家路由保持良好均衡（两座种子平均专家负载均分布在 `0.17–0.25`），显著优于固定 ODE，但在缺失静置松弛段且跨多化学体系电压窗口的异构域中，仅靠截断单圈 50 点 `Q(V)` 线性专家难以捕获跨圈演化细节。
3. **放宽为隐藏 PDE 与 B-样条 KAN 显著释放表达力（`DeepHPM`: `0.0013677` → `PINN4SOH`: `0.0009964` → `PGKAN-Traj`: `0.0007443`）**：
   - 保持完全相同的 18 维早期因果特征输入，`PGKAN-Traj` 借助 B-样条 `efficient_KAN` 的局部样条基表达能力与稀疏符号 PDE 约束（81 项多项式库 + L1 稀疏 + 退化感知加权），将 `PINN4SOH-Traj` 误差直降 **25.3%**，并在 `HUST` (`0.0007095`) 与 `Stanford_2` (`0.0005843`) 上表现极其强劲。
4. **`ElectroSSM (176K)` 的结构性优势来源**：
   - 上述所有外部 PINN / KAN / 闭式曲线模型均将电化学信息压缩在圈级摘要统计或静态曲线快照上，在退化预测端施加物理约束；而 `ElectroSSM` 将**多尺度 RC 极化动力学与物理过电位监督直接嵌入单圈连续充-静-放波形的 Mamba2 状态空间递推内部**，在不损失高维波形演化信息的前提下保持仅 `176K` 参数。正因如此，`ElectroSSM` 在超早前缀 `S=10` 领先 `PGKAN-Traj` 高达 **27.8%**（`0.0006036 vs 0.0008361`），并在 `MATR`（`-37.5%`）、`Tongji`（`-62.0%`）、`SNL`（`-35.6%`）、`CALCE`（`-35.9%`）和 `ISU_ILCC`（`-18.3%`）全面大幅占优。

---

## 六、交付文件与可复现性清单

- 源码目录：`scripts/phase_baseline_phys/`
  - `efficient_kan_official.py`（官方 `USTC-AI4EEE/PGKAN` 逐字复用）
  - `run_tiv_pinn_traj.py`（`Verhulst-PINN-Traj` 与 `DeepHPM-PINN-Traj`）
  - `run_pgkan_traj.py`（`PGKAN-Traj`）
  - `run_hybridpred_traj.py`（`HybridPred-Traj`）
  - `run_imoe_traj.py`（`iMOE-Traj`）
  - `evaluate_phys_baselines.py`（统一认证评估 + 10,000 次配对 Cluster Bootstrap + SHA256 回执）
- 报告与数据目录：`reports/phase_baseline_phys/`
  - `physics_baselines_audit.md`（导师指定基线源码审计 + 权威同行评审基线调研）
  - `phys_baselines_report.md`（本总报告）
  - `phys_baselines_summary.csv`、`phys_baselines_per_seed.csv`、`phys_baselines_per_prefix.csv`、`phys_baselines_per_domain.csv`、`phys_baselines_per_cell.csv`、`phys_baselines_bootstrap.csv`
  - `phys_baselines_receipt.json`（含全部官方 commit / Zenodo ZIP SHA256、预测与权重 SHA256 及 `test_accessed: false`）
