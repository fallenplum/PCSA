# T0R State-Alignment Lambda Audit

## 目的

本审计检验当前残差坐标

\[
R=Y-S_K
\]

是否近似等于跨 dataset target-variance 的最优线性状态对齐。对每个 LODO development fold、每个 horizon，先按 source dataset 计算

\[
\mu_Y(d,h)=\mathbb{E}[Y_{K+h}\mid d],\qquad
\mu_K(d)=\mathbb{E}[S_K\mid d],
\]

再计算

\[
\lambda_h^*=\frac{\operatorname{Cov}_d(\mu_Y,\mu_K)}
{\operatorname{Var}_d(\mu_K)}.
\]

这里的方差和协方差是 **dataset-equal 的总体矩**，不是按电池数量加权的 sample-level 矩。

## 协议与数据边界

- 上下文长度：100 cycles。
- horizons：50、100、200、500、1000 cycles。
- folds：HUST、ISU_ILCC、RWTH、MATR。
- 统计行只来自每个 LODO fold 的 source-train 电池；没有使用 source-validation、outer-test 或 target-domain 标签。
- SOH 先从编码坐标解码为真实 SOH：`SOH = 0.8 + 0.2 * encoded_SOH`。
- primary 统计要求每个 source dataset 至少 10 个有效电池；另存至少 3 个有效电池的 sensitivity 结果。
- 本实验无训练、无模型预测、无新增参数。

## Primary 结果

| Horizon | Primary folds | mean \(\lambda_h^*\) | median | fold std | mean \(|\lambda^*-1|\) | mean \(B_1\) | mean \(B_{\lambda^*}\) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4 | 1.0904 | 1.0824 | 0.0162 | 0.0904 | 4.1265e-05 | 1.1519e-05 |
| 100 | 4 | 1.1506 | 1.1398 | 0.0211 | 0.1506 | 1.1655e-04 | 3.3644e-05 |
| 200 | 4 | 1.1616 | 1.1783 | 0.0323 | 0.1616 | 7.8362e-04 | 6.7074e-04 |
| 500 | 4 | 1.0707 | 1.1473 | 0.1661 | 0.1763 | 8.2193e-04 | 7.2323e-04 |
| 1000 | 2 | 0.7708 | 0.7708 | 0.0000 | 0.2292 | 1.3293e-04 | 0 |

其中 (B_1=B_{\lambda=1})。在 50、100、200 cycles，四个 fold 都有 primary 估计；500 cycles 仍有四个 fold，但离散度明显增大；1000 cycles 只剩两个 primary fold，属于低覆盖率结果。

## 结论

1. **现有 \(\lambda=1\) 是有效的方向性坐标，但没有被该审计证明为方差最优尺度。**
2. 在 50 cycles，\(\lambda^*\) 平均为 1.0904，距离 1 尚可；但 100 和 200 cycles 稳定偏向约 1.15–1.16，四个 fold 均未落在 \(|\lambda^*-1|\le 0.1\) 内。
3. \(B_{\lambda^*}\) 始终不大于 \(B_1\)，说明按该线性准则重新缩放 anchor 可以进一步压低跨域均值方差。相对 \(B_1\)，50 和 100 cycles 的平均降低约 72% 和 71%；200 和 500 cycles 的降低约 14% 和 12%。这些比例只描述这项统计量，不代表预测误差提升。
4. 1000 cycles 的 \(B_{\lambda^*}=0\) 来自仅有两个 primary domain 的退化几何情形，不能作为强证据，也不应据此设计最终模型。

因此，本轮更准确的机制结论是：

> **简单的 \(Y-S_K\) 确实显著压缩了 source-domain target 均值差异，但最优线性尺度在短中期通常大于 1；“anchor 原理成立”和“\(\lambda=1\) 已最优”是两个不同命题，当前只支持前者。**

## 优势与风险

### 优势

- 直接由跨域均值矩推导，不依赖模型容量、优化器或随机种子。
- 使用真实 SOH 坐标，避免编码尺度改变 \(\lambda\) 的数值解释。
- source-train-only 且无 outer-test 访问，审计边界清楚。
- 同时报告 primary 与小域 sensitivity，能识别 horizon 覆盖不足。

### 风险

- 这是 source-domain distribution audit，不是 held-out target 泛化实验；不能直接宣称新的 \(\lambda\) 会降低 LODO MAPE。
- dataset 均值会隐藏域内电池异质性；\(\lambda^*\) 只针对域均值方差目标。
- 500 和 1000 cycles 的有效域数量减少，长 horizon 估计不稳定。
- 本轮没有做 \(\lambda\)-parameterized model retraining，因此没有验证把 \(\lambda^*\) 写入 decoder 后是否会改变优化或误差。

## 复核文件

- 锁定协议：[T0R_STATE_ALIGNMENT_LAMBDA_LOCK.json](../configs/T0R_STATE_ALIGNMENT_LAMBDA_LOCK.json)
- 运行脚本：[run_t0r_state_alignment_lambda.py](../scripts/run_t0r_state_alignment_lambda.py)
- 审计脚本：[audit_t0r_state_alignment_lambda.py](../scripts/audit_t0r_state_alignment_lambda.py)
- 逐 fold 估计：[lambda_estimates.csv](../results/t0r_state_alignment_lambda/lambda_estimates.csv)
- horizon 汇总：[horizon_summary.csv](../results/t0r_state_alignment_lambda/horizon_summary.csv)
- 域资格统计：[eligibility_counts.csv](../results/t0r_state_alignment_lambda/eligibility_counts.csv)
- 审计结果：[T0R_AUDIT.json](../results/t0r_state_alignment_lambda/T0R_AUDIT.json)

