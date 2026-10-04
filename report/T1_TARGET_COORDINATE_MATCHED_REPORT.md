# T1 Target-Coordinate Matched Screening

## 目的

本实验只改变预测坐标，复用 N1-C0/H0 的 RAW+SOH backbone：GlobalConv、4 层 Transformer 和 direct trajectory head 保持不变。三组使用同一单种子、初始化、DataLoader 顺序、AdamW、40 epoch 上限、patience=10、source-validation dataset-macro MAPE 选择。

A0 直接预测 encoded SOH；A1 预测 residual 并加回同一 battery 在 cycle 100 的 encoded SOH；A2 使用每个 split 内固定无自映射置换后的 anchor，train 和 validation 都使用该置换。real SOH 只在 MAPE 计算中按 `0.8 + 0.2 * encoded` 转换。

## 结果

| Cell | HUST | ISU_ILCC | RWTH | MATR | 四折均值 MAPE (%) | 相对 A0 |
|---|---:|---:|---:|---:|---:|---:|
| A0 absolute | 1.614473742 | 1.758167904 | 2.078903504 | 1.857698822 | 1.827310993 | +0.000000000 pp |
| A1 true anchor | 1.687502513 | 1.700294070 | 1.973151544 | 1.670496312 | 1.757861110 | -0.069449883 pp |
| A2 permuted anchor | 5.273600562 | 6.530208585 | 6.665312231 | 5.993855143 | 6.115744130 | +4.288433137 pp |

A0 四折均值为 **1.82731099311123%**，与 reproduction gate 的四个锁定值逐项相同，最大差异 0。A1 均值降低 **0.0694498832 个百分点**，在 4 个 fold 中有 3 个优于 A0；A2 均值升高 **4.2884331370 个百分点**，4 个 fold 均劣于 A0。

## 匹配与隔离审计

- 每个 fold 的三组初始模型 state hash 相同。
- 每个 fold 的三组所有共同训练 epoch 的 source-row order hash 相同。
- 三组参数量相同；A2 train/validation 置换均无 fixed point。
- 12 个 run 均成功完成；未保留 checkpoint。
- outer test 未索引，target labels 未用于训练或选择。

## 结论与边界

**T1 screening positive：true-state anchor 在当前单种子、四个 development folds 上同时优于 A0 与 A2，满足本轮锁定的均值和至少 3/4 fold 规则。** 这支持“target-coordinate contraction 与预测增益相连”的 screening 结论。

该结果仍是单种子 development evidence，不能替代 multi-seed 或 outer LODO test。下一阶段可以单独评估 State-Anchored Degradation Transformer；本轮没有改变 backbone，也没有提前引入新 decoder。

## 文件

- `configs/T1_TARGET_COORDINATE_MATCHED_LOCK.json`：协议锁定
- `scripts/run_t1_target_coordinate_matched.py`：可复核 runner
- `audit/T1_PROTOCOL_AUDIT.json`：匹配、置换和数据隔离审计
- `results/t1_target_coordinate_matched/`：四折训练历史、validation per-battery、source-domain risk 和汇总
- `results/t1_target_coordinate_matched/T1_COMPLETION.json`：完成标记
