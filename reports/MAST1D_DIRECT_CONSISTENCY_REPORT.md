# MAST1D D3 Direct Anchored + Consistency Loss

## 设计

D3 完全复用 D0 的 GlobalConv + 4-layer Transformer、direct 128-query anchored head、数据、四个 cutoff、分组 sampler、AdamW、学习率、weight decay、epoch、patience 和 seed 2024。唯一改变是训练目标：

\[
\mathcal L_{D3}=\mathcal L_{\mathrm{pred}}+0.1\mathcal L_{\mathrm{consistency}}.
\]

consistency loss 使用六个 cutoff pair 的 masked MSE，训练时只使用 source-train 中同一 battery 的可用 future target；source-validation 只用于 checkpoint selection，outer test 未访问。

## exact-match 审计

- 四折均完成。
- D0 与 D3 参数量均为 **807,652**。
- 四折 D3 初始模型 hash 均与对应 D0 formal run 一致。
- 四折 training history 均记录到正的 consistency loss。
- 所有 leakage flags 为 false。

## D0 vs D3

| fold | D0 MAPE (%) | D3 MAPE (%) | D3−D0 (pp) |
|---|---:|---:|---:|
| HUST | 1.7566 | 1.7246 | -0.0320 |
| ISU_ILCC | 1.6692 | 1.6600 | -0.0092 |
| RWTH | 1.9350 | 1.9335 | -0.0015 |
| MATR | 1.8716 | 1.8527 | -0.0189 |
| **四折均值** | **1.8081** | **1.7927** | **-0.0154** |

| cutoff pair | D0 mean C (pp) | D3 mean C (pp) | D3−D0 (pp) |
|---|---:|---:|---:|
| 25→50 | 0.3739 | 0.3526 | -0.0213 |
| 25→75 | 0.5825 | 0.5512 | -0.0313 |
| 25→100 | 0.7524 | 0.7117 | -0.0408 |
| 50→75 | 0.3211 | 0.3018 | -0.0193 |
| 50→100 | 0.5038 | 0.4755 | -0.0283 |
| 75→100 | 0.3173 | 0.3040 | -0.0133 |
| **整体均值** | **0.4752** | **0.4495** | **-0.0257** |

## 判定

在当前四折、单 seed、source-validation 证据下：

- \(C_{D3}<C_{D0}\)：**是**，下降 0.0257 percentage points，六个 pair 均下降。
- \(MAPE_{D3}<MAPE_{D0}\)：**是**，下降 0.0154 percentage points，四个 fold 均下降。

因此 consistency objective 同时改善了组合一致性和验证预测误差，当前不能按“只具审美正确性”停止。由于只有一个 seed，且只在四个开发折上验证，置信度评级为**中等**；这不是 outer LODO 泛化结论，也不能排除该改善来自单 seed 的优化轨迹差异。是否进入多 seed 或更完整 outer protocol，应在保留这份 matched 结果后单独锁定，不能把当前结果升级为最终模型结论。

## 产物

- `configs/MAST1D_DIRECT_CONSISTENCY_LOCK.json`
- `scripts/run_mast1d_direct_consistency.py`
- `scripts/audit_mast1d_direct_consistency.py`
- `results/mast1d_direct_consistency/D3_AUDIT.json`
- `results/mast1d_direct_consistency/comparison_by_fold.csv`
- `results/mast1d_direct_consistency/comparison_by_pair.csv`
- `results/mast1d_direct_consistency/summary_by_pair.csv`
- `results/mast1d_direct_consistency/summary_by_pair_target.csv`
