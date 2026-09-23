# PCSA 协议下 No-LoRA 多种子结果

生成时间：2026-09-23T10:47:36.968642+00:00

## Li LODO

以 10 个 held-out 数据集等权计算 macro MAPE。每个数据集先对电池 MAPE 求均值，再对数据集求均值。Δ = No-LoRA − Full；正值表示 Full 较优。

| Seed | Full macro (%) | No-LoRA macro (%) | Δ (pp) | Full 较优数据集数 |
|---:|---:|---:|---:|---:|
| 42 | 3.9922 | 4.1279 | 0.1356 | 7 |
| 2024 | 3.9151 | 4.1801 | 0.2650 | 7 |
| 3407 | 3.7570 | 4.2594 | 0.5024 | 6 |

## Li-only 训练后的零样本跨化学结果

测试集为封存的 Na-ion 或 Zn-ion 电池；训练和验证只使用 Li-ion。指标按目标电池求均值，并逐 seed 与同协议 Full 对照。

### Na-ion

| Seed | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) | 电池数 |
|---:|---:|---:|---:|---:|
| 42 | 1.7582 | 1.9491 | 0.1909 | 31 |
| 2024 | 1.7044 | 2.2583 | 0.5539 | 31 |
| 3407 | 1.2216 | 2.5759 | 1.3543 | 31 |

三种子平均 Δ：0.6997 pp；跨 seed 样本标准差：0.5953 pp。

### Zn-ion

| Seed | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) | 电池数 |
|---:|---:|---:|---:|---:|
| 42 | 12.9265 | 12.1665 | -0.7600 | 94 |
| 2024 | 11.8714 | 11.4720 | -0.3994 | 94 |
| 3407 | 12.0029 | 12.1020 | 0.0991 | 94 |

三种子平均 Δ：-0.3535 pp；跨 seed 样本标准差：0.4314 pp。

## 协议与审计

- Li LODO：30/30 个 Full/No-LoRA 配对数据集-种子单元通过 DONE、锁定 split、checkpoint selection test seal、测试产物哈希和训练命令一致性审计。
- Cross-chemistry：6/6 个 target-seed 配对单元通过相同审计；split 审计确认 train/validation 仅含 Li 电池，test 与 Li 源电池不重叠。
- Na/Zn 的 No-LoRA 特征提取使用 CPU；PCSA head 与 evaluation 沿用 Full PCSA 的 GPU/AMP 路径。为避免 GPU 重叠，本地 baseline 在当前单元结束后暂停，再运行这些 No-LoRA 单元；未调整训练超参数。
- seed42 历史 Li 特征缓存原始清单缺少 backbone checkpoint 哈希。报告保留这项证据缺口；Na/Zn 新缓存会记录已解析的本地 checkpoint snapshot 哈希。
- 结果为实测描述统计。三个随机种子不足以支持强显著性推断。

## 结果文件

- `results/no_lora_pcsa_multiseed/summary.json`
- `results/no_lora_pcsa_multiseed/li_lodo_per_dataset.csv`
- `results/no_lora_pcsa_multiseed/crosschem_per_target.csv`
- `results/no_lora_pcsa_multiseed/per_cell_results.csv`
- `results/no_lora_pcsa_multiseed/audit.json`
