# MAST1 D0 Prediction Consistency Audit

## 目的

本审计检查同一电池在不同 observation cutoff 下，对同一 future target 的 D0 direct anchored 预测是否满足状态转移组合关系：

\[
C_{a,b,t}=\left|\hat\Delta_{K_a\to t}-(S_{K_b}-S_{K_a})-\hat\Delta_{K_b\to t}\right|.
\]

其中 \(K\in\{25,50,75,100\}\)，future target 为 200、300、500、1000、2000 cycles。SOH 在计算前从 encoded SOH 解码到真实坐标。误差使用同一 target cycle 的 decoded real-SOH MAPE；每个 pair 的相关性以两个 cutoff 的 MAPE 均值作为误差变量。

## 协议与复现门

- 只使用 HUST、ISU_ILCC、RWTH、MATR 四个开发折的 source-validation。
- D0 没有保存 checkpoint，因此按原 seed 2024、数据、分组 sampler、optimizer 和 40 epoch 协议确定性 replay。
- 四个 replay selected model state hash 与正式 D0 完全一致；验证 MAPE 的最大绝对差为 \(1.62\times10^{-8}\) 个百分点。
- 不访问 outer test，不使用 held-out target labels，不进行训练目标修改。
- replay 临时目录在审计后删除。

## D0 consistency 结果

下表汇总五个 target cycle；详细的 pair × target 结果在 `results/mast1_d0_prediction_consistency/summary_by_pair_target.csv`。

| cutoff pair | mean C (percentage points) | median C | p90 C | Pearson(C,error) | Spearman(C,error) |
|---|---:|---:|---:|---:|---:|
| 25→50 | 0.3739 | 0.2491 | 0.8726 | 0.1655 | 0.2514 |
| 25→75 | 0.5825 | 0.3865 | 1.3793 | 0.2741 | 0.4660 |
| 25→100 | 0.7524 | 0.4811 | 1.7455 | 0.2998 | 0.5132 |
| 50→75 | 0.3211 | 0.1986 | 0.8027 | 0.2257 | 0.3755 |
| 50→100 | 0.5038 | 0.2904 | 1.1850 | 0.2395 | 0.4030 |
| 75→100 | 0.3173 | 0.1654 | 0.8111 | 0.1993 | 0.3131 |

整体 mean C 为 **0.4752 percentage points**。六个 cutoff pair 的 pooled Pearson 和 Spearman 均为正，尤其 25→100 的 Spearman 为 0.5132。这支持“consistency defect 与 forecast error 有关联”的方向性诊断，但它是描述性相关，不包含显著性检验；在 target cycle 分层后，长 horizon 样本数较少，相关性会出现波动，不能把该结果表述为因果证明。

## 结论边界

在当前开发集上，D0 的跨 anchor consistency defect 不是纯粹审美属性：较大的 \(C\) 与较大的 forecast error 呈中等程度正相关。下一步 D3 需要同时检查：

1. consistency 是否下降；
2. source-validation MAPE 是否下降。

只有两者同时成立，consistency loss 才有预测用途；若只降低 \(C\) 而 MAPE 不降，应停止该模块。

## 产物

- `configs/MAST1_D0_PREDICTION_CONSISTENCY_LOCK.json`
- `scripts/audit_mast1_d0_prediction_consistency.py`
- `scripts/mast1_prediction_consistency.py`
- `results/mast1_d0_prediction_consistency/provenance.json`
- `results/mast1_d0_prediction_consistency/decision.json`
- `results/mast1_d0_prediction_consistency/prediction_rows.csv`
- `results/mast1_d0_prediction_consistency/consistency_rows.csv`
- `results/mast1_d0_prediction_consistency/summary_by_pair.csv`
- `results/mast1_d0_prediction_consistency/summary_by_pair_target.csv`
