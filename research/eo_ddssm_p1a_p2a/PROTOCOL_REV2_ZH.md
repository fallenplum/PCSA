# EO-DDSSM P1-A + P2-A 并行机制归因与 Anchor 信息审计协议（rev2）

## 1. 两条并行路径与访问门禁
- **P1-Preflight → P1-A**：2×2 完整因子对照（`D` = SOH 读出是否包含闭环反馈 16 槽；`V` = 是否启用 `0.1·L_V` 电压辅助损失），复用经认证的 4 个 R4 `M10` 控制单元（若复算通过）并新增 12 个正式源训练单元。
- **P2-A1 + P2-A2**：严格 source-train only（`target_reads = 0`）的 Anchor 可辨识性诊断，无需等待 P1-A。A 层冻结 R4 `M10` 128 维 summary（已曝光主干辅助诊断）；B 层零主干曝光严格 inner-LODO（独立跨来源主判据）。
- **目标域强门禁**：P1 目标评分仅在 P1 全部 16 单元源封存（`P1_SOURCE_SELECTIONS_SEALED.json`）**且** P2-A 全部源诊断与决策表封存（`P2_DECISION.json`、`P2_SOURCE_ONLY_RECEIPT.json`）后统一执行一次，`target_optimizer_updates = 0`。

## 2. P1-A 开关定义与梯度门禁
- `D=0`：仅在 SOH 读出端将 `delta_z_read[5]`、`innovation_dynamic/sV[1]`、`log1p(E_total)[10]` 置零；保留 `z_open`、8 个点级 mask、phase_sign、shared20 及 `V_prior` 原闭环递推。
- `V=0`：总损失为 `L_SOH`，加权 `L_V` 恒为零且不进入反向；仅记录 detached 诊断 `L_V`。
- 预验收逐 loss、逐参数行/列核验结构断路（`STRUCTURAL_NONE` / `CONNECTED_EXACT_ZERO`）与活跃路径，并进行固定 `tau` 下的 `R/G/gamma/mode` 显式干预与 AdamW 单步审计。

## 3. P2-A 特征块与防假阴性非对称决策表
- 特征块严格基于前 100 条 clean 物理 VIQ（仅用原源域 `scaler.json` 作单位解码，不入模）：`R`（相对残差/u/跨度/积分）、`V`（同支持绝对电压与 `V_ref_raw`）、`S`（主候选 `log(Qref/1Ah)`，另设原始尺度敏感性）、`M`（共同支持与覆盖 mask）。
- 主 Probe：带未惩罚截距的 native SOH anchor Ridge（`alpha = 0.01`，inner-train 标准化，电池等权拟合、域等权评估）；预注册非线性敏感性：32 隐层 SiLU MLP，AdamW `lr=3e-4, wd=0.01`，固定 300 full-batch updates，双 seed（2024/1234），无早停/留出调参。
- 实用优先级参考阈值：native anchor MAE 改善 `>= 0.002`（0.2 SOH pp），非统计显著性门槛；严格按 rev2 第 4.6 节非对称决策表判定，不得以曝光主干 A 层阴性否决 B 层阳性。
