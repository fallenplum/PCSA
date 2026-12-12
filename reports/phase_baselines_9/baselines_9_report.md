# Phase Baselines-9：9 大外部基线统一协议复现与严格对比审计

> **协议**：BatteryLife V10，`Liion_split_seed2024`，`Train_578 → VAL_183`（7 个来源域），`S ∈ {10,25,50,100}`，`seed ∈ {42,2024}`。
> **硬件**：RTX A6000（服务器 GPU 0/5）+ 本地 RTX 4060（仅 `PG-LSTM`）。
> **红线**：`test_accessed = False`；无缺失官方源码（`MISSING_OFFICIAL_CODE` 为空）；新增训练 16 次（Batch A 12 + Batch B 4），`BatteryMFormer (Full)` 与 `ElectroSSM (A4)` 复用认证制品，零重训。
> **评估口径**：全部预测反归一化为真实 SOH 后统一送入认证评估器 `evaluate_predictions_full`；Bootstrap 使用精确 `eq_cell_chg_mse`（带 `valid_chg` 掩码，并断言均值与主表一致，差 < 1e-12），按老化工况簇配对重采样 10,000 次。

## 1. 主结果（VAL_183，双种子均值，按 Cell Change MSE 升序）

| 排名 | 模型 | 阵营 | 训练参数 | 推理参数 | Cell Chg MSE | 种子差 | Point MAPE | Macro MSE | ElectroSSM 相对降幅 | 域胜率 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **ElectroSSM (A4)** | 单圈物理 Mamba2（本文） | 184,058 | 178,804 | **0.000612** | 0.000002 | **1.9553%** | **0.000554** | — | — |
| 2 | PG-LSTM | 物理约束 LSTM | 295,554 | 295,554 | 0.000739 | 0.000013 | 2.1198% | 0.000648 | +17.06% | 6/7 |
| 3 | CPMLP | 跨圈 MLP | 2,796,168 | 2,795,912 | 0.000806 | 0.000018 | 2.1723% | 0.000738 | +23.97% | 6/7 |
| 4 | CPTransformer | 跨圈 Transformer | 128,655,376 | 64,650,120 | 0.000832 | 0.000030 | 2.2151% | 0.000808 | +26.40% | 7/7 |
| 5 | BatteryMFormer (Full) | 电池轨迹专用 | 24,422,675 | 5,126,025 | 0.000836 | 0.000027 | 2.1644% | 0.000782 | +26.75% | 7/7 |
| 6 | CP-Mamba | 常规跨圈 Mamba2 | 64,728,440 | 64,728,440 | 0.000876 | 0.000011 | 2.2631% | 0.000777 | +30.11% | 6/7 |
| 7 | TimeMixer++ | 通用多尺度 | 113,882,511 | 113,882,511 | 0.000962 | 0.000018 | 2.3981% | 0.000914 | +36.30% | 7/7 |
| 8 | IC2ML | 增量容量 CNN+Attn | 8,572,138 | 8,572,138 | 0.001056 | 0.000081 | 2.5768% | 0.000982 | +42.00% | 7/7 |
| 9 | PatchTST | 通用分块 Transformer | 65,478,536 | 65,478,536 | 0.001157 | 0.000080 | 2.7312% | 0.001234 | +47.07% | 7/7 |
| 10 | iTransformer | 通用倒置 Transformer | 6,825,224 | 6,825,224 | 0.001187 | 0.000081 | 2.7045% | 0.001144 | +48.41% | 7/7 |

## 2. 配对 Cluster Bootstrap（ElectroSSM vs 各基线，10,000 次，95% CI）

| 对比 | 相对降幅 | 95% CI | CI 严格脱离 0 | 改善电芯占比 |
|---|---:|---|:---:|---:|
| vs PG-LSTM | +17.06% | [+5.72%, +27.24%] | 是 | 59.6% |
| vs CPMLP | +23.97% | [+11.48%, +35.56%] | 是 | 61.2% |
| vs CPTransformer | +26.40% | [+15.00%, +36.95%] | 是 | 66.7% |
| vs BatteryMFormer (Full) | +26.75% | [+15.73%, +36.06%] | 是 | 66.7% |
| vs CP-Mamba | +30.11% | [+20.48%, +39.17%] | 是 | 71.0% |
| vs TimeMixer++ | +36.30% | [+25.04%, +45.45%] | 是 | 73.8% |
| vs IC2ML | +42.00% | [+33.11%, +49.90%] | 是 | 79.8% |
| vs PatchTST | +47.07% | [+35.05%, +58.38%] | 是 | 77.6% |
| vs iTransformer | +48.41% | [+39.82%, +56.73%] | 是 | 83.1% |

ElectroSSM 对全部 9 个基线的 CI 下界均 > 0。BatteryMFormer 对比与此前 Phase IntraMamba-Final 的 +26.76% [+15.75%, +36.09%] 基本一致（重采样种子不同所致的微小差异）。

## 3. 分前缀 Cell Change MSE

| 模型 | S=10 | S=25 | S=50 | S=100 |
|---|---:|---:|---:|---:|
| ElectroSSM (A4) | 0.000650 | 0.000609 | 0.000595 | 0.000615 |
| PG-LSTM | 0.000763 | 0.000732 | 0.000732 | 0.000739 |
| CPMLP | 0.000761 | 0.000781 | 0.000830 | 0.000873 |
| CPTransformer | 0.000776 | 0.000803 | 0.000849 | 0.000917 |
| BatteryMFormer (Full) | 0.000839 | 0.000812 | 0.000842 | 0.000874 |
| CP-Mamba | 0.000826 | 0.000843 | 0.000896 | 0.000966 |

ElectroSSM 在四个前缀均最优，且随观测增多误差下降；CPMLP / CPTransformer / CP-Mamba 的误差随 S 增大反而上升。

## 4. 分域观察（完整表见 `baselines_9_per_domain.csv`）

ElectroSSM 的域胜率为 7/7（BatteryMFormer、CPTransformer、TimeMixer++、IC2ML、PatchTST、iTransformer）或 6/7（PG-LSTM、CPMLP、CP-Mamba）。**未取胜的域需如实说明**：
- `CALCE`（仅 4 颗电芯）：CPMLP（0.000190）、CP-Mamba（0.000232）优于 ElectroSSM（0.000442）；
- `HUST`：PG-LSTM（0.000822）优于 ElectroSSM（0.000919）；
- 该结果与 IntraMamba-Final 中 `CALCE` 样本少、域间波动大的结论一致，样本量不足以对单域下结论。

## 5. 四大阵营结论

1. **物理/时序专用阵营**：`PG-LSTM`（物理单调+平滑损失）是最强基线（0.000739），但差距仍达 17.06%。其单调违背率在 VAL 上仍为 42%–46%（`s42=0.455`，`s2024=0.425`），说明 λ_mono=1.0 的温和物理损失并未真正约束轨迹形态，其优势更可能来自简单的 LSTM + 17 维工况/锚点元数据 + 12 维曲线池化的低方差表征，而非物理约束本身。
2. **CyclePatch 跨圈阵营**：`CPMLP`（2.8M）优于 `CPTransformer`（128.7M）与 `CP-Mamba`（64.7M），参数量与精度不成正比。**将跨圈 Transformer 换成 Mamba2（CP-Mamba）没有带来收益**（0.000876 vs 0.000832），说明 ElectroSSM 的优势不来自“Mamba”这一骨干本身，而来自单圈连续物理波形表示与辅助电压监督。
3. **电池专用大模型**：`BatteryMFormer (Full)`（24.4M，含 Qwen3 工况嵌入）与 CPTransformer 持平，未体现大参数量优势。
4. **通用时序阵营**：`TimeMixer++`、`PatchTST`、`iTransformer` 明显落后（0.000962–0.001187），与其未针对电池曲线结构设计相符。

## 6. 异常与方法学说明（请在引用结论时注意）

- **训练预算不对称**：ElectroSSM 采用固定 60 epoch、无早停；所有基线按官方配置在 `VAL_183` 验证损失上早停（patience 30–50，多数最优 epoch 在 13–226 之间）。基线因此间接使用了 VAL_183 选择 checkpoint，这对基线**有利**而非不利，不会夸大 ElectroSSM 的优势。
- **多前缀训练样本数不同**：基线沿官方做法用 1..100 全前缀（约 57,800 样本/epoch），ElectroSSM 仅用 4 个前缀（2,312 样本/epoch）。
- **未做逐模型超参搜索**：基线使用官方 NA-ion/通用脚本中的推荐超参（官方 Li-ion 最优仅公布了 BatteryMFormer），`TimeMixer++` 用 `bs=64×2` 梯度累积等效官方 128。不排除个别基线在本数据划分上调参后可进一步提升。
- **IC2ML 因果检验强度有限**：其输入由数据集在 `c > S` 处直接置零，因此其“未来扰动”检验主要验证数据管线而非模型内部掩码；其余模型的检验为向 `c > S` 注入高斯噪声（量级 10），所有模型最大差异均为 `0.00e+00`。
- **TimeMixer++ 最优 epoch 偏早**（ep 13–17），之后验证损失上升，属过拟合早停，非未收敛；`iTransformer`/`PatchTST` 种子间差异较大（≈8e-5），结论稳健性相对较弱。
- **PG-LSTM 单调违背率**见上；若要真正检验“物理约束”路线，应加大 λ_mono 或改用结构性单调解码，本轮按任务约定未调参。
- **推理延迟**非同一硬件批次测量（本地 4060 仅 PG-LSTM 训练，推理延迟取自该设备，约 292 ms），跨模型延迟仅供参考。
- **IC2ML 峰值显存 22.7 GB**：因其官方 CNN 分支对整批 `[B,1,100,150]` 做 Inception，已在 GPU 0 并行时一度 OOM 并重跑，结果不受影响。

## 7. 交付文件

`stage0_inventory.md`、`baselines_9_summary.csv`、`baselines_9_per_prefix.csv`、`baselines_9_per_domain.csv`、`baselines_9_paired_bootstrap.csv`、`baselines_9_repro_receipt.json`（含源码 SHA256、超参、`test_accessed:false`、每次运行的 checkpoint/预测哈希）。

PHASE_BASELINES_9_DONE — STOP
