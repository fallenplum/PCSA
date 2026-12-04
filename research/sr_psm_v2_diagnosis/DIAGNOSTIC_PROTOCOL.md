# SR-PSM V2-Diagnosis 完整诊断协议

- 协议版本：`sr_psm_v2_diagnosis_v1`
- 执行分支：`codex/sr-psm-v2-diagnosis`（自 `codex/sr-psm-v2-idea-validation` 派生）
- 目标定位：零新增深度模型训练、零权重更新的机理归因与跨域泛化诊断，为后续架构决策提供可核验定量证据。

---

## 1. 严格执行边界与禁止事项

1. **零新增训练与零权重变更**：禁止微调、重训或对 `V2-C0`、`V2-C1`、`V2-C2` 任何参数执行 `optimizer.step()`；诊断前后均校验全部 12 个封存 checkpoint 的 SHA256 哈希。
2. **零历史文件改动**：禁止修改 `research/sr_psm_v2_idea_validation/`、`scripts/sr_psm_v2/` 及任何历史预测存档、评分器或历史评分掩码。
3. **目标域访问声明**：开发目标域 `ISU_ILCC` 与 `MATR` 已在历史迭代中曝光，本轮全部目标域结果均严格标注 **`post_hoc_diagnostic = True`**，不构成独立盲测；严禁运行 `RWTH` 或其余 7 个扩展域。
4. **探针无泄漏规则**：全部线性探针（Ridge Anchor 探针、Logistic 数据集身份探针）与路径均值统计均**仅在 `source-train` 干净视图上拟合**并预先封存，禁止依据目标域表现调整正则系数、特征选择或干预幅度。

---

## 2. 执行流程

`Input Audit -> Diagnostic Lock -> D1 Source Replay & Target Post-Hoc -> D2 Source Diagnostics -> Probe Seal -> D2 Target Post-Hoc Diagnostics -> Section 10 Audits -> Joint Final Decision`

1. **Stage 1 (`INPUT_AUDIT.json`)**：逐一校验 12 个模型 checkpoint、12 份 `source_predictions.npz`、12 份目标预测 `.npz`、认证评分器 `metrics.py`、`train/val/test.npz` 与静态缓存哈希；按 `battery_id` 核验 `C0` 与 `C1` 对齐、合法 Anchor 交集数（`ISU 130/142`，`MATR 103/103`）及 ISU 三口径超源支持样本数。
2. **Stage 2 (`DIAGNOSTIC_LOCK.json`)**：锁定 D1 五臂与 6 项恒等检验、窗口与退化体制分层定义、探针超参数（`Ridge alpha=10.0`，`LogisticRegression C=1.0`）、敏感性预测距离（`{500, 1000, 3000, 4900}` 圈）与绝对尺度扰动系数（`c in {0.8, 1.25}`）。
3. **D1（`D1_*.csv`）**：在不重训权重前提下构造加法交叉臂 `D1-00 / D1-11 / D1-01 / D1-10` 与乘法敏感性对照 `D1-01-Mul`，分别按 `full_cohort` 与 `valid_anchor_intersection` 报告全窗、分窗、分体制指标、精确 MSE 恒等分解与单折单种子共同电池配对 Bootstrap 统计（固定种子 `20261204`）。
4. **D2-A（`D2_GENERALIZATION_GAP.csv`、`D2_SOURCE_DOMAIN_METRICS.csv`）**：在相同聚合口径下严格核算 `Gap = Target - Source-Val` 与 `Ratio = Target / Source-Val`，并将 `source-val` 与 `source-train` 按真实源数据集与窗口拆解，核查 `Point MAPE` 与 `Macro MAPE` 差异来源。
5. **D2-B（`D2_ANCHOR_PROBE.csv`、`D2_DOMAIN_PROBE.csv`）**：基于干净前向视图提取冻结表征（C0 的 `H1, H0`；C1 的 `Summary, h_K, AnchorInput, DynamicsInput`），执行 B1（`source-train -> source-val`）与 B2（`source-train` 内按真实来源留一）线性 Ridge 探针以及 Logistic 来源识别探针（显式披露 `CALCE=0`、`UL_PUR=0` 于 `source-val`），封存探针后再做目标域后验检验。
6. **D2-C（`D2_RATE_MAPPING.csv`、`D2_RATE_SENSITIVITY.csv`）**：核算 `r_b, r0, r_K` 与固定未来窗口对数损伤速率 `D_true(s) = -log(H_true(s)/H_true_anchor)` 的 Pearson/Spearman 相关性、速度校准偏差、源内条件残差分解，以及 C1 ODE 在 `{500, 1000, 3000, 4900}` 圈的局部敏感度与尺度归一化扰动影响。
7. **D2-D（`D2_FROZEN_INTERVENTIONS.csv`）**：执行 7 组单路径均值替换敏感性诊断及 `c in {0.8, 1.25}` 物理一致尺度反事实扰动（严格仅比较预测偏移，不使用原标签算“准确率”）。
8. **Section 10 技术修正与联合裁决（`TECHNICAL_CORRECTIONS.md`、`RESEARCH_DECISION.json`）**：完成 C1 梯度有效参数量实测审计（确认 `Lambda` 1,040 参数任务梯度归零）、C2 膝点触发口径核对与历史数值回放核查，并按第 3.10 与第 9 节规则输出客观研究路线裁决。
