# EO-DDSSM 最终研究决策与八项核心问题回答

本文汇总分支 `codex/eo-ddssm-final-validation` 上 **实验 A（FreeSpectrum 消融）** 与 **实验 B（P3 十域单种子 LODO）** 经联合封存与零泄漏核验（[FINAL_VALIDATION_SOURCE_SEAL.json](FINAL_VALIDATION_SOURCE_SEAL.json)、[FINAL_VALIDATION_EVAL_RECEIPT.json](FINAL_VALIDATION_EVAL_RECEIPT.json)）后的完整科学证据，直接回答协议第 9 节全部 8 个关键研究问题。

---

## 第 9 节八大问题逐一正式回答

### 1. 固定 Fick 扩散谱是否具有独立预测价值？
- **结论：未获充分支持（落入第 7 节“情况 B”）**。
- 依据（见 [FREESPECTRUM_REPORT_ZH.md](FREESPECTRUM_REPORT_ZH.md)、[FREESPECTRUM_METRICS.csv](FREESPECTRUM_METRICS.csv) 与 [FREESPECTRUM_SPECTRAL_DYNAMICS.csv](FREESPECTRUM_SPECTRAL_DYNAMICS.csv)）：在 4 个可学习有序谱单元上，`spectrum_delta` 确实接收到了稳定非零的 SOH 梯度（100 步均值梯度范数 `2.85e-3 ~ 5.20e-3`）并发生实质性谱漂移（选模点 `mu_l2_shift = 0.188 ~ 0.396`），排除了“优化停滞假阴性”。然而，两域双种子配对等域 `full` 目标 `Macro MAPE` 为 **Fixed `6.0428%` vs Free `6.0517%`（差值 `+0.0090%`）**，`seed=2024` 微跌 `-0.0076%`、`seed=1234` 微升 `+0.0255%`。在相同状态空间观察器与下游 SSM 下，可学习局部有序谱与固定 Fick 谱几乎完全等效，不能声称“固定 Fick 模态比例”带来了显著优于可学习有序谱的独立精度增益，也不支持真实物理电化学状态可辨识性结论。按极简参数原则保留 `FixedSpectrum`（101,459 参数）为主模型，不晋升 `FreeSpectrum`。

### 2. 当前 `Route-10` 的十域等域 `MAPE`、`MAE`、`RMSE` 是多少？
- **十域等域均值（Equal-Domain Mean，`seed=2024`，`full` 窗口，576 颗电池 / 425,767 点）**：
  - **等域 `Macro MAPE`：`5.8463%`**（精确值 `5.846255%`）
  - **等域 `MAE`：`0.051554`**（SOH 单位；即 `5.155%` SOH）
  - **等域 `RMSE`：`0.056410`**
  - *(同时按协议区分并报告：十域等域 `Point MAPE = 6.7643%`；全 576 颗电池合并宏平均 `Macro MAPE = 6.0476%`、`MAE = 0.053937`、`RMSE = 0.058985`。详见 [P3_DOMAIN_METRICS.csv](P3_DOMAIN_METRICS.csv)。)*

### 3. 相对于历史最强时序 Baseline，整体是否领先？
- **结论：总体十域点估计排第 1 / 13，但领先不具备统计学普遍优势，且在扩展域落后。**
- 依据（见 [P3_BASELINE_COMPARISON.csv](P3_BASELINE_COMPARISON.csv) 与 [P3_PAIRED_STATISTICS.csv](P3_PAIRED_STATISTICS.csv)）：
  - 在 13 个 `seed=2024` 可比 `VIQ-only` 模型中，`EO-DDSSM-Route-10` 以 **101,459** 参数（仅为 `Mamba3-Direct` 的 57.3%、`TimeMixerPP-VIQ` 的 0.16%）取得等域 MAPE **第 1 名（`5.8463%`）**。
  - 对比历史第 1 时序 Baseline **`Mamba3-Direct`（`6.0907%`）**：`Route-10` 等域差值 `-0.2444%`，配对分层 Bootstrap 95% 置信区间 **`[-0.5886%, +0.0726%]` 跨过 0（非显著）**。更重要的是：**`Route-10` 的总均优势主要由 2 个开发暴露域（`Route-10` `6.0809%` vs `Mamba3-Direct` `11.4588%`，因 `Mamba3-Direct` 在 `MATR` 高达 `14.682%`）贡献；而在 8 个扩展评估域上，`Mamba3-Flow`（`4.6698%`）与 `Mamba3-Direct`（`4.7486%`）显著优于 `Route-10`（`5.7876%`）。**
  - 对比 **`TimeMixerPP-VIQ (time_batched_v2)`（`6.4964%`）**：`Route-10` 在十域等域均值上统计显著领先 **`-0.6502%`**（95% CI `[-1.0277%, -0.2701%]`），但在全 576 颗电池合并均值上接近打平（`6.0476%` vs `5.9069%`, `+0.1407%`）。

### 4. 在多少个域获胜，在哪些域失败？
- **对比 `Mamba3-Direct`：胜 `5 / 10` 域，负 `5 / 10` 域（330 / 576 电池更优）**：
  - **获胜域（5 域）**：`MATR`（`4.242%` vs `14.682%`, `-10.440%`）、`MICH`（`4.838%` vs `7.415%`, `-2.577%`）、`HUST`（`6.416%` vs `8.677%`, `-2.260%`）、`Stanford_2`（`4.270%` vs `4.865%`, `-0.595%`）、`ISU_ILCC`（`7.920%` vs `8.236%`, `-0.316%`）。其中仅 `3/8` 扩展域获胜。
  - **失败域（5 域）**：最严重为 **`RWTH`**（`12.943%` vs `5.140%`, **`+7.804%`**，0/48 电池获胜），其次为 `Tongji`（`3.706%` vs `2.147%`, `+1.559%`）、`SNL`（`4.741%` vs `4.474%`, `+0.267%`）以及两小样本域 `CALCE`（n=5, `5.232%` vs `2.994%`, `+2.238%`）与 `UL_PUR`（n=2, `4.154%` vs `2.278%`, `+1.876%`）。
- **对比 `TimeMixerPP-VIQ (time_batched_v2)`：胜 `6 / 10` 域，负 `4 / 10` 域（285 / 576 电池更优）**：
  - 获胜 `HUST` (`-7.187%`)、`UL_PUR` *(n=2, `-6.353%`)*、`MICH` (`-3.786%`)、`ISU_ILCC` (`-1.108%`)、`SNL` (`-0.599%`)、`CALCE` *(n=5, `-0.570%`)*；失败 `RWTH` (`+10.699%`)、`Tongji` (`+1.683%`)、`Stanford_2` (`+0.406%`)、`MATR` (`+0.313%`)。

### 5. 性能改善来自 Anchor、Change 还是误差抵消？
- **结论：三者并存，且远程与特定域的精度严重依赖正负交叉项误差抵消（见 [P3_ANCHOR_CHANGE_DECOMPOSITION.csv](P3_ANCHOR_CHANGE_DECOMPOSITION.csv)）。**
  - **近程（`near`）**：误差几乎完全由内生 Anchor 水平决定（10 域等域 `anchor_MSE = 0.002083` vs `change_MSE = 0.000212`）。
  - **中远程与尾部（`far800`/`tail`）**：Change 退化项成为主导（`tail` 5 域等域 `change_MSE = 0.007438` vs `anchor_MSE = 0.002626`）。
  - **显著的负交叉项抵消**：在 `MATR`（83.5% 电池，`cross_term = -0.002050`）、`HUST`（100% 电池，`-0.001676`）、`SNL`（78.1%，`-0.001168`）及 `tail` 窗（76.5%，`-0.004432`）上，Anchor 偏置与 Change 偏置呈异号互消；事后 Oracle 真锚点诊断反而使 `tail` 误差恶化 `+0.00773`。
  - **同号正误差耦合放大（`RWTH` 失效机制）**：在 `RWTH`（`0 / 48` 负交叉项）上，正 Anchor 偏置（`+0.0446`）叠加正 Change 偏置（`+0.0644`），产生 **`cross_term = +0.005733`** 的同号放大，导致高达 `+0.1090` 的系统性 SOH 高估与 `12.9434%` 误差。

### 6. 超源支持外推缺陷是否在其他域重复出现？
- **结论：因源训练域包含结构性差异，其他 9 折未形成超源支持测试点，但在唯一存在的 `ISU_ILCC` 折上该缺陷完全重复出现。**
  - 当 `ISU_ILCC` 进入源训练集时，其余 9 折的稀疏/稠密源支持边界扩展至 `4884 / 4904` 圈，使得该 9 个目标域 **超支持电池数为 `0`**（全部记 `NA`，见 [P3_SOURCE_SUPPORT_AUDIT.csv](P3_SOURCE_SUPPORT_AUDIT.csv)）。
  - 唯一留出 `ISU_ILCC` 的折叠（源支持边界 `3187 / 3197`）中，11 颗长寿命超边界电池（`6566` 点）的 `Macro MAPE = 13.9149%`，`signed_bias = -0.11517`，且 Anchor+Change 呈较大负交叉项抵消（`change_MAE = 0.14351`、`cross_term = -0.016910`）。这证实完整监督配方下的 `Route-10` 仍不具备真正的超源支持外推能力。

### 7. 当前模型的 `Inspiration–Insight–Methodology` 是否获得对应实验支持？
- **分层严谨裁决**：
  - **获得中–高支持部分（架构级）**：以仅 `101,459` 参数实现十域等域 `5.8463%`（优于千万级 `TimeMixerPP-VIQ` 与同量级 `Vanilla-Mamba2-Flow`，整体微弱领先 `Mamba3-Direct`），且全 10 域均能在无 `lambda_V` 辅助及无非法推理标签下收敛，证明**“轻量耗散状态空间 + 非对称反馈路由（Anchor 用有反馈 `H1`，Change 用无反馈 `H0`）”**具有高效的特征组织价值。
  - **未获支持 / 须撤回或降级的主张（物理与泛化边界）**：
    1. “固定 Fick 扩散谱模态比例具有不可替代的独立精度价值” → **不支持**（FreeSpectrum 与 FixedSpectrum 相差 `<0.01%`）；
    2. “学到了经过验证的真实锂浓度/极化物理状态” → **不支持**（`mu`/`tau` 存在参数共线替代，且与预测能力无显著绑定）；
    3. “十域无短板普适外推与真超支持外推” → **不支持**（8 个扩展域均值 `5.788%` 落后 `Mamba3-Direct` `4.749%`，`RWTH` 失效达 `12.943%`，且超支持域低估至 `13.915%`）。

### 8. 是否值得补齐另外两个历史种子并进入论文撰写，还是需要重新审视核心科学假设？
- **明确建议：** **需要先修正论文核心科学假设表述，并优先完成 `RWTH` 系统性正偏置机制诊断；在此基础上再补齐 `seed=1234` 与 `31415` 完成多种子投稿验证（而非直接以强物理假设原稿投稿）。**
  1. **为何不能直接按原最强假设投稿**：当前两项严格控变量实验均给出了清醒的边界证据——FreeSpectrum 说明“精确固定 Fick 谱比率”并非必要条件；8 个扩展域对比说明 `Route-10` 相比 `Mamba3-Direct`/`Mamba3-Flow` 在非开发域（尤其是 `RWTH`）尚无普适统治力；Anchor–Change 分解显示部分中远程表现依靠误差抵消且超源支持外推失败。若仍宣称“精确物理态辨识 + 固定扩散谱唯一最优 + 全域强超越”，将在审稿中被消融数据与扩展域表格直接反驳。
  2. **合理的论文重定位与下一步最小闭环**：
     - 将贡献定位收束为：**面向早期少循环电池健康预测的“超轻量（~100K 参数）电化学启发耗散状态空间框架与非对称反馈路由设计”**，诚实将固定 Fick 谱作为结构性先验初始化（与可学习有序谱表现持平且省参），并完整公开 `RWTH` 与超支持边界限制作为工程/机制诊断深度亮点。
     - **先排查再扩种子**：建议先针对 `RWTH`（`+0.109` 同向正偏）做零重训前向与个体校准审计，随后再对 8 个新建 LODO 折补训 `seed=1234` 和 `31415`（总计新增 16 个单元）形成严格三随机种子对照，同步完成投稿。

---

## 最终证据分级汇总

| 证据维度 | 依据文件 | 可信度 | 核心结论 |
|---|---|---|---|
| 工程与协议合规 | [FREESPECTRUM_PREFLIGHT.csv](FREESPECTRUM_PREFLIGHT.csv), [FINAL_VALIDATION_SOURCE_SEAL.json](FINAL_VALIDATION_SOURCE_SEAL.json), [FINAL_VALIDATION_EVAL_RECEIPT.json](FINAL_VALIDATION_EVAL_RECEIPT.json) | 极高 | 0 目标泄漏，4 复用控制跨卡差异 `<=4.09e-6`，MSE 恒等式误差 `<=1.39e-17` |
| FreeSpectrum 消融 | [FREESPECTRUM_METRICS.csv](FREESPECTRUM_METRICS.csv), [FREESPECTRUM_SPECTRAL_DYNAMICS.csv](FREESPECTRUM_SPECTRAL_DYNAMICS.csv) | 高 | 情况 B：梯度有效但精度几乎等同 FixedSpectrum (`+0.009%` 差) |
| P3 十域总体与对比 | [P3_BASELINE_COMPARISON.csv](P3_BASELINE_COMPARISON.csv), [P3_PAIRED_STATISTICS.csv](P3_PAIRED_STATISTICS.csv) | 中高 *(单种子)* | 10 域第 1 (`5.8463%`)；胜 `TimeMixerPP v2` 显著，对 `Mamba3-Direct` CI 跨 0 且 8 扩展域落后 |
| 机制与边界归因 | [P3_ANCHOR_CHANGE_DECOMPOSITION.csv](P3_ANCHOR_CHANGE_DECOMPOSITION.csv), [P3_WINDOW_METRICS.csv](P3_WINDOW_METRICS.csv) | 高 | 确认负交叉项抵消、`RWTH` 同向正偏故障及 `ISU_ILCC` 超支持外推重现 |
