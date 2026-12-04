# SR-PSM V2-Diagnosis 复现与执行说明

- 协议版本：`sr_psm_v2_diagnosis_v1`
- 分支：`codex/sr-psm-v2-diagnosis`（自 `codex/sr-psm-v2-idea-validation` 派生）
- 执行硬件 / 精度：仅运行冻结评估、线性探针与零更新敏感性检验，在本地 Python 环境与 CUDA 推理（`FP32`，`TF32 off`）执行，耗时数分钟；**零新增深度模型训练、零优化器步、零 `RWTH` 或其余 7 扩展域评测**。

---

## 1. 按固定协议顺序执行的命令

请在仓库工作区根目录下按以下顺序执行：

```bash
# Stage 1 & 2: 输入身份审计、12 单元 SHA256 锁定、干净输入缓存与诊断协议锁
python -m scripts.sr_psm_v2_diagnosis.audit_and_lock

# Stage 3: D1 Anchor-Change 交叉替换诊断（Source-Val Replay 与 Target Post-Hoc）
python -m scripts.sr_psm_v2_diagnosis.run_d1

# Stage 4: D2-A 同口径泛化差距/源域分解 + D2-B 冻结特征提取、封存源域探针与后验目标检验
python -m scripts.sr_psm_v2_diagnosis.run_d2_probes

# Stage 5: D2-C 速率映射/长视距灵敏度 + D2-D 单路径均值替换/尺度不变反事实 + Section 10 梯度/膝点审计
python -m scripts.sr_psm_v2_diagnosis.run_d2_rates_interventions

# Stage 6: 联合判定（Section 3.10 + Section 9 + Section 10）并复核 12 个 Checkpoint 哈希未变
python -m scripts.sr_psm_v2_diagnosis.decide

# Stage 7: 运行回归与边界门禁测试
python -m pytest tests/test_sr_psm_v2_diagnosis.py -q
```

---

## 2. 完整交付物清单（共 18 个文件，位于 `research/sr_psm_v2_diagnosis/`）

| # | 文件 | 核心用途 |
|---:|---|---|
| 1 | [DIAGNOSTIC_PROTOCOL.md](DIAGNOSTIC_PROTOCOL.md) | 零更新/防泄漏执行边界与 8 阶段诊断协议 |
| 2 | [INPUT_AUDIT.json](INPUT_AUDIT.json) | 12 份 Checkpoint、预测 `.npz`、数据缓存与交集对齐校验 |
| 3 | [DIAGNOSTIC_LOCK.json](DIAGNOSTIC_LOCK.json) | 预先锁定的 D1/D2 指标、探针超参、敏感性尺度与干预配置 |
| 4 | [D1_MAIN_METRICS.csv](D1_MAIN_METRICS.csv) | `D1-00 / D1-11 / D1-01 / D1-10 / D1-01-Mul` 主表（两队列 + MSE 恒等） |
| 5 | [D1_WINDOW_METRICS.csv](D1_WINDOW_METRICS.csv) | 6 标准窗 + `inside_source_support` + ISU 超源支持 3 口径 |
| 6 | [D1_REGIME_METRICS.csv](D1_REGIME_METRICS.csv) | 4 类退化体制（含 `recovery_gt_0005`）分层结果 |
| 7 | [D1_PAIRED_STATISTICS.csv](D1_PAIRED_STATISTICS.csv) | 单折单种子共同电池配对 Bootstrap 95% CI 与逐细胞胜率 |
| 8 | [D2_GENERALIZATION_GAP.csv](D2_GENERALIZATION_GAP.csv) | 同口径（`cert_macro / cell_macro / point`）`Target - Source-Val` 与比值 |
| 9 | [D2_SOURCE_DOMAIN_METRICS.csv](D2_SOURCE_DOMAIN_METRICS.csv) | `source_train` 与 `source_val` 逐来源、逐窗口、三聚合对比 |
| 10 | [D2_ANCHOR_PROBE.csv](D2_ANCHOR_PROBE.csv) | `Ridge(alpha=10)` 健康探针：B1、B2 源内留一及 `post_hoc` 目标检验 |
| 11 | [D2_DOMAIN_PROBE.csv](D2_DOMAIN_PROBE.csv) | `LogisticRegression(C=1)` 源域 9 类拟合与 `val_present7` 指标与混淆矩阵 |
| 12 | [D2_RATE_MAPPING.csv](D2_RATE_MAPPING.csv) | `r_b, r_0, r_K` 对真实对数损伤速率校准、相关性及 OLS `R²` 条件分解 |
| 13 | [D2_RATE_SENSITIVITY.csv](D2_RATE_SENSITIVITY.csv) | `500 / 1000 / 3000 / 4900` 圈 ODE 对 `r_0` 与 `r_b` 的积分敏感度 `S_0, S_b` |
| 14 | [D2_FROZEN_INTERVENTIONS.csv](D2_FROZEN_INTERVENTIONS.csv) | 7 组单路径均值替换干预与 `c in {0.8, 1.25}` 尺度反事实偏移 |
| 15 | [TECHNICAL_CORRECTIONS.md](TECHNICAL_CORRECTIONS.md) | C1 实测有效参数 `71,981`、C2 膝点三口径、源验证三聚合核对 |
| 16 | [FINAL_DIAGNOSIS_REPORT_ZH.md](FINAL_DIAGNOSIS_REPORT_ZH.md) | 综合诊断分析与第 13 节 8 个关键问题逐条回答 |
| 17 | [RESEARCH_DECISION.json](RESEARCH_DECISION.json) | 结构化联合裁决（含 `ANCHOR_PROTECTION_NECESSARY_BUT_CHANGE_EVIDENCE_INSUFFICIENT`） |
| 18 | [REPRODUCE.md](REPRODUCE.md) | 本复现入口与执行边界说明 |

---

## 3. 核心防泄漏与不变性保证

1. **权重不可变性**：`decide.py` 与 `tests/test_sr_psm_v2_diagnosis.py` 均二次校验 12 个封存 checkpoint 的 SHA256 与 `INPUT_AUDIT.json` 严格一致；`section_10_1` 梯度审计仅执行单次 `.backward()` 后立即验证 `pre_post_state_sha_match = true`。
2. **历史资产零修改**：`research/sr_psm_v2_idea_validation/*` 与 `scripts/sr_psm_v2/*` 在整个诊断过程中保持完全只读，未作任何修改。
3. **目标域访问声明**：所有涉及目标域 `ISU_ILCC` 与 `MATR` 的输出均标注 `post_hoc_diagnostic = True`；所有探针与路径均值均严格只使用 `source_train` 干净视图拟合并事先封存，**绝不触发 `RWTH` 或其余 7 个扩展域**。
