# NO_LORA_SEED42 实验报告

## Executive summary

本实验按当前正式 PCSA 协议完成 10 个 Li-ion LODO 折，seed=42，K=100。Full 使用已审计的正式结果；Full-NoLoRA 使用原始冻结 Moirai-MoE 表征并重新训练同一 Full PCSA 头。主指标为先按电池计算 MAPE，再对 10 个数据集等权平均。

- Full: **3.992227%**
- Full-NoLoRA: **4.127856%**
- Δ(NoLoRA−Full): **0.135629 个百分点**
- 数据集配对 Δ 的 bootstrap 95% 区间：[-0.255779, 0.447051] 个百分点；区间包含 0。
- Full 更优数据集：7/10；配对电池数：576

## Protocol audit

- 唯一变量是 Battery-LoRA ON/OFF；两组均使用 hidden_dim=128、2 层 Transformer、4 heads、pattern=12D、state=11D、stage pyramid=[1,4,8]、128 anchors、dual-coordinate、K=100、40 epochs、patience=15、batch=512、AdamW、learning rate=5e-4。
- Full-NoLoRA 没有 LoRA 模块，Moirai 参数全部冻结；每个 held-out dataset 使用独立特征缓存。
- 验证期间 test 保持 sealed；验证锁之后只开启一次外部 test。
- 旧的 GRU residual Final 路径未参与本实验。

## Main table

| Dataset | Batteries | Full MAPE (%) | Full-NoLoRA MAPE (%) | Δ NoLoRA−Full (pp) | Full better |
|---|---:|---:|---:|---:|:---:|
| CALCE | 5 | 2.896455 | 3.127807 | 0.231352 | yes |
| HUST | 44 | 10.972670 | 11.366391 | 0.393722 | yes |
| ISU_ILCC | 142 | 4.192526 | 4.775935 | 0.583409 | yes |
| MATR | 103 | 2.646160 | 3.135823 | 0.489663 | yes |
| MICH | 30 | 3.697780 | 3.329637 | -0.368143 | no |
| RWTH | 48 | 3.021728 | 3.801237 | 0.779509 | yes |
| SNL | 32 | 2.959866 | 2.977110 | 0.017244 | yes |
| Stanford_2 | 101 | 6.221765 | 4.923693 | -1.298071 | no |
| Tongji | 69 | 1.224721 | 1.211099 | -0.013621 | no |
| UL_PUR | 2 | 2.088601 | 2.629829 | 0.541228 | yes |

## Dataset analysis

正的 Δ 表示关闭 Battery-LoRA 后误差上升，支持 LoRA 对该 held-out dataset 的帮助；负的 Δ 表示 NoLoRA 更优。结论只基于预先锁定的 test 结果，不按 test 结果重新选择模型。

本次 seed42 的等数据集平均 Δ 为 0.135629 个百分点，bootstrap 95% 区间为 [-0.255779, 0.447051]，包含 0。方向上 Full 在 7/10 个数据集更优；单 seed 结果不能证明跨随机种子的稳定差异。

## Representation diagnostics

正式 Full 的大体量 fold feature cache 未保留，因此未伪造 h_raw/h_lora cosine drift 或 norm ratio。`representation_diagnostics.csv` 对 10 折明确记录该缺口；NoLoRA 特征本身的冻结与无 LoRA 参数审计已通过。

## Files and gates

- `manifest.json`：本次结果的协议和锁定信息副本。
- `parameter_audit.json`：Moirai、LoRA、PCSA 参数审计。
- `leakage_audit.json`：划分、归一化、test 封存和折级缓存审计。
- `macro_summary.json`、`per_dataset_results.csv`、`per_cell_results.csv`、`paired_deltas.csv`：主结果。
