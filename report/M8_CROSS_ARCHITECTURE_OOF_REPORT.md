# M8.0 — Cross-Architecture Information-Budget Audit

## 结论

在不接触最终 outer test 的前提下，按照冻结的 M6/M7 source-train 内部三折 OOF 协议完成了 **45 个 fit（5 架构 × 3 折 × 3 seed）**，覆盖 480 个唯一 source-train 电池。结果不支持“当前 Mamba2 优势稳定来自 SSM carry”这一强结论。

与参数匹配的局部卷积网络相比，Anchored Mamba2 的平均 dataset-macro MAPE 低 **0.0434 个百分点**（Mamba2 1.6485%，局部卷积 1.6919%），但三折收益为 +0.0361、−0.0122、+0.1063 个百分点；逐 seed 只有 2/3 为正，source-domain 最大回归为 0.1275 个百分点。因此按预注册门槛判为 **NO_GO**。局部卷积已经复现了大部分总体表现，剩余均值差异不足以单独证明递推状态的必要性。

Reset Mamba2 相对连续 carry Mamba2 的差异也很小：连续 carry 的平均优势仅 **0.0104 个百分点**，配对正向 4/9，三折中 1 折回归，判为 **NO_GO**。这说明在本协议的 K=100 电池任务上，SSM carry 尚未显示出稳定、独立的开发集收益。

Anchored Transformer 的平均 MAPE 为 1.6749%，比 Mamba2 高 0.0265 个百分点；该差异同样没有通过一致性门槛。BatteryMFormer 在这个严格 K=100、零 condition、CE/EE 置零并加 SOH100 固定 anchor 的适配路径下为 7.5002%，明显弱于前三类架构。这个结果只说明本次匹配适配路径的表现，不能替代其原生训练协议下的既有 baseline 结论。

## 锁定协议与信息预算

- 数据范围：仅 HUST source-train 的 480 个电池，固定 3 折 assessment（163/161/156），每折另取固定 10% domain-stratified selection 集；未索引、未读取、未评估最终 outer test。
- 输入：K=100、`[100, 4, 300]` 标准化 V/I/Q/SOC 曲线；SOH prefix 仅使用可观测 K=100；CE/EE 物理通道按 M6/M7 协议置零。
- Anchor：Transformer、连续 Mamba2、Reset Mamba2、局部卷积和 BatteryMFormer 均使用固定 SOH100 additive anchor；BatteryMFormer 的 aging-condition embedding 为全零，SOC 使用第四曲线通道。
- 训练：seed `2024/42/3407`，batch 32，AdamW，`lr=3e-4`，weight decay `1e-4`，最多 40 epoch，patience 10，内选集按 domain-macro future-only MAPE 选 checkpoint，assessment 只评估一次。
- 局部卷积：四层 token MLP + depthwise causal k4，hidden=452，活动参数 629,616；连续 Mamba2 为 631,440，绝对相对差异 0.289%，锁定容差 0.5%。

## 架构总体结果

| 架构 | 平均 MAPE (%) | seed/fold 单元数 | h50 | h100 | h200 | h400 | long |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchored Transformer | 1.6749 | 9 | 0.4238 | 0.6014 | 0.8511 | 1.3127 | 3.3037 |
| Anchored Mamba2 | **1.6485** | 9 | **0.4194** | **0.5672** | **0.8223** | **1.2895** | 3.4081 |
| Reset Mamba2 | 1.6589 | 9 | 0.4356 | 0.5787 | 0.8374 | 1.3007 | 3.3699 |
| 参数匹配局部卷积 | 1.6919 | 9 | 0.4411 | 0.5855 | 0.8403 | 1.3402 | **3.3607** |
| BatteryMFormer matched adapter | 7.5002 | 9 | 3.8245 | 4.2179 | 5.1126 | 6.2974 | 12.3072 |

## 预注册配对门槛

正号均表示第一项误差减去 Mamba2 误差，即 Mamba2 更好。

| 对比 | 平均增益 (pp) | 正配对 | 正折数 | 正 seed 数 | 改善电池比例 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| Transformer − Mamba2 | 0.0265 | 6/9 | 2/3 | 1/3 | 57.9% | **NO_GO** |
| Reset − Mamba2 | 0.0104 | 4/9 | 2/3 | 2/3 | 51.3% | **NO_GO** |
| LocalConv − Mamba2 | 0.0434 | 7/9 | 2/3 | 2/3 | 61.0% | **NO_GO** |
| BatteryMFormer − Mamba2 | 5.8518 | 9/9 | 3/3 | 3/3 | 99.6% | PASS（仅该适配路径） |

局部卷积对比的 horizon 增益为 h50 `+0.0217`、h100 `+0.0182`、h200 `+0.0179`、h400 `+0.0506`、long `−0.0474` pp；局部卷积在 long horizon 反而略好，说明优势没有随预测时距单调积累。

## 证据与复核

- 锁定配置：[M8_CROSS_ARCHITECTURE_OOF_LOCK.json](../configs/M8_CROSS_ARCHITECTURE_OOF_LOCK.json)
- 独立审计：[M8_COMPLETION.json](../results/m8_cross_architecture/M8_COMPLETION.json)、[MECHANISM_GATES.json](../results/m8_cross_architecture/MECHANISM_GATES.json)
- 模型汇总：[MODEL_SUMMARY.csv](../results/m8_cross_architecture/MODEL_SUMMARY.csv)
- 配对结果：[EFFECT_SUMMARY.csv](../results/m8_cross_architecture/EFFECT_SUMMARY.csv)、[PAIRED_EFFECTS.csv](../results/m8_cross_architecture/PAIRED_EFFECTS.csv)
- 逐电池与域风险：[PHYSICAL_BATTERY_EFFECTS.csv](../results/m8_cross_architecture/PHYSICAL_BATTERY_EFFECTS.csv)、[SOURCE_DOMAIN_EFFECTS.csv](../results/m8_cross_architecture/SOURCE_DOMAIN_EFFECTS.csv)
- 45/45 FP32 selected-weight replay：[M8_SELECTED_WEIGHT_REPLAY.json](../audit/M8_SELECTED_WEIGHT_REPLAY.json)
- 交付验证：[M8_DELIVERY_VERIFICATION.json](../audit/M8_DELIVERY_VERIFICATION.json)

FP32 replay 的 45 个单元全部通过，最大逐电池 MAPE 重算差异低于 `1e-5`。所有 assessment artifact 的 battery ID、fold lineage、lock hash 和 checkpoint hash 均通过验证；outer test 状态保持 `SEALED_NOT_RUN`。

## 研究判断

**当前最稳妥的判断是：简单局部网络能够复现 Mamba2 的大部分总体收益，而 Mamba2 的 SSM carry 尚未通过严格 OOF 审计证明必要。** 因此下一步不应继续堆叠新的 Horizon Correction 或选择性更新模块；若继续研究，应先围绕能区分局部卷积与 SSM 的机制诊断，特别是 long-horizon、跨 domain 和逐电池失败模式，并保持相同信息预算与 matched control。

BatteryMFormer 的适配结果存在明显方法风险：它的参数规模、原生 decoder/memory 结构和本次 40-epoch 训练预算与 M0/M1 家族不同。因此该行适合作为“同输入协议下的外部强模型审计”，不适合作为 Mamba2 机制结论的 matched-capacity 对照。
