# B6 P2 单种子严格 Gate 开发报告

## 结论

**P2 = UNSUPPORTED**。完整 source-train 分支复用 P1 的冻结预测；gate 只在严格 OOF 数据上拟合，采用独立固定哈希 80/20 gate-train/meta 划分。source-validation 不参与拟合或 early stopping；预测权重先保存，再读取验证未来标签评价。

## 性能和机制

| 配置 | B0 (%) | B5 (%) | GLOBAL-MIX (%) | B6 (%) | B0-B6 (pp) | alpha Spearman | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| HUST | 1.571700 | 1.495361 | 1.419389 | 1.402946 | +0.168754 | -0.1270 | 0.4435 |
| ISU_ILCC | 1.387546 | 1.468891 | 1.385611 | 1.396178 | -0.008632 | 0.0909 | 0.4580 |
| RWTH | 1.877036 | 1.731224 | 1.735750 | 1.725319 | +0.151717 | 0.0877 | 0.6595 |
| MATR | 1.597275 | 1.724887 | 1.538972 | 1.571054 | +0.026221 | 0.0252 | 0.5146 |

四折 macro：B0=1.608389%，B5=1.605091%，SIMPLE-AVG=1.512395%，GLOBAL-MIX=1.519931%，B6=1.523874%。

B6 相对 B0 增益=+0.084515 pp；相对 B5 增益=+0.081217 pp；相对 GLOBAL-MIX 增益=-0.003943 pp。HUST/ISU_ILCC hard mean 增益=+0.080061 pp。

Oracle recovery 为有定义的逐折比值等权平均：0.2384；分母非正的折排除并在 JSON 明确记录。alpha MAE=0.4082，alpha Spearman=0.0192，branch-choice ROC-AUC=0.5189，balanced accuracy=0.5200。

## 主门槛

- `macro_gain_vs_B0_ge_0.08pp`: **PASS**
- `improves_vs_B0_on_at_least_3_of_4`: **PASS**
- `hard_mean_HUST_ISU_nonregression`: **PASS**
- `no_fold_regression_over_0.15pp`: **PASS**
- `beats_global_mix_by_0.04pp`: **FAIL**
- `recovers_30pct_oracle_gain`: **FAIL**

机制门：**FAIL / MECHANISM_UNSUPPORTED**。性能和机制须同时通过才能支持 dual-space adaptive decoding。

## 行为与失败分析

阈值 0.5 的 hard routing：正确 96，错误 95。强偏好定义为分支 MAPE 差至少 0.15 pp：B0 强优 77，B5 强优 71；差不超过 0.05 pp 的近似持平电池 17。阈值仅用于报告，未参与拟合或选择。代表轨迹按电池 ID 哈希选取，与未来误差无关。所需六张 P2 图见 report/figures/b6_dsad/05–10。

## 最终问题回答与边界

1–4：分支互补，Hard/Convex 上界及相对固定混合 headroom 见 P1 报告。
5–6：前缀特征预测偏好的证据以本报告的 Spearman/AUC 和机制门为准。
7–11：B6 相对 B0/B5/GLOBAL-MIX、oracle recovery 与 hard mean 均已量化；满足全部门槛才认定成功。
12：P2B 六个新配置只在 P2 PASS 后开启。
13–14：P3 未开启，B6 formal macro MAPE 及相对正式 B0 3.430013% 的改善均未估计。
15：本轮 dual-space adaptive decoding 双重支持结论以 P2 状态为准。

## 优势与劣势（风险）

优势：严格 OOF gate 监督；144 维输入和微型架构固定；固定 5000 点预测残差不使用真实未来长度；未在验证结果之后调参。

风险：单种子、重复开发集和 inner/full-source 分支表征差异限制外推；Oracle headroom 不能等同部署收益。置信度：本轮数字与门槛判定为高，正式泛化未验证。
