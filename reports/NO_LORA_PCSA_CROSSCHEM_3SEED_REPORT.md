# PCSA 协议下 No-LoRA 跨化学零样本结果

生成时间：2026-09-23T04:04:21.919461+00:00

Li-only 训练与验证后，在封存的 Na-ion 或 Zn-ion 测试电池上评估；目标化学训练和选模标签数均为 0。每个 seed 的指标先对目标电池 MAPE 求均值。Δ = No-LoRA − Full；正值表示 Full 较优。

| Target | Seed | 电池数 | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) |
|---|---:|---:|---:|---:|---:|
| Na-ion | 42 | 31 | 1.7582 | 1.9491 | 0.1909 |
| Na-ion | 2024 | 31 | 1.7044 | 2.2583 | 0.5539 |
| Na-ion | 3407 | 31 | 1.2216 | 2.5759 | 1.3543 |
| Zn-ion | 42 | 94 | 12.9265 | 12.1665 | -0.7600 |
| Zn-ion | 2024 | 94 | 11.8714 | 11.4720 | -0.3994 |
| Zn-ion | 3407 | 94 | 12.0029 | 12.1020 | 0.0991 |

## 协议与审计

- 通过完整 DONE、split、测试产物哈希、Full 配对命令及特征清单审计：6/6 个 target-seed 单元。
- Split 审计确认训练/验证只包含 Li 电池，目标测试电池与 Li 源电池不重叠。
- No-LoRA backbone 冻结且未加载 Battery-LoRA；Na/Zn 特征提取记录了 Moirai 本地 checkpoint 哈希。PCSA head 配置与 Full 一致，head/evaluation 使用 GPU/AMP。
- 三个 seed 用于描述跨种子稳定性；不据此作显著性结论。

## 结果文件

- `results/no_lora_pcsa_multiseed/crosschem_summary.json`
- `results/no_lora_pcsa_multiseed/crosschem_per_target.csv`
- `results/no_lora_pcsa_multiseed/crosschem_per_cell.csv`
- `results/no_lora_pcsa_multiseed/crosschem_audit.json`
