# N22：T2R 历史-水平残差校正的外层审计

## 审计边界

本报告只读取 N22 已完成的标量与逐电池结果，没有重新训练，也没有重新访问外层测试数据。N22 包含两个新 cell 的 60 个拟合，并复用 N13 H0_DIRECT 的 30 个严格匹配控制拟合。每个新拟合使用相同的 H0 主路径、40 个 epoch、AdamW、相同 source-train/source-validation 选择协议和 862,310 个参数。C1 是等参数的 horizon-only capacity control；C2 才接收 H0 的 history summary。校正系数从零初始化，因此初始输出与 H0 完全一致。

独立审计结果：**PASS**。共检查 60 个新拟合、30 个复用 H0 拟合；所有新拟合均为 COMPLETE，锁文件、runner 哈希、父 runner 哈希、初始 base 哈希、参数计数、selected epoch、source/test 指标重算和无 checkpoint 约束均通过。27 个拟合由初始锁定 runner 产生，33 个拟合由修复 UL_PUR 全 NaN tau 序列化并支持断点续跑的 runner 产生；修复只改变了 `null` 序列化和已完成 artifact 的安全复用，没有改变模型、数据、优化器或选择协议。没有发现 `.pt/.pth/.ckpt/.npy/.npz` 临时产物。

## 外层 equal-dataset 结果

| Cell | 外层 MAPE (%) | 相对 C0 增益 (pp) |
|---|---:|---:|
| C0：H0 direct anchored | 2.763750 | — |
| C1：horizon-only 等容量控制 | 2.862759 | -0.099009 |
| C2：history-horizon field | 2.765353 | -0.001603 |

C2 相对 C0 的 domain bootstrap 95% 区间为 [-0.136215, +0.097485] pp。相对 C1 的区间为 [+0.025507, +0.182774] pp。

## C2 的逐域差异

这里的增益定义为 C0 MAPE − C2 MAPE，正值表示 C2 更好。

| 外层域 | C0 − C2 (pp) |
|---|---:|
| CALCE | +0.062663 |
| HUST | -0.525102 |
| ISU_ILCC | +0.161387 |
| MATR | -0.055416 |
| MICH | +0.129597 |
| RWTH | +0.189915 |
| SNL | +0.086821 |
| Stanford_2 | -0.044269 |
| Tongji | -0.033583 |
| UL_PUR | +0.011960 |

C2 相对 C0 改善 6/10 个域、2/3 个 seed、15/30 个 fold-seed 配对，平均增益为 **-0.001603 pp**。预注册门槛要求平均至少 +0.03 pp、至少 6/10 域、2/3 seed、18/30 配对；C2 只满足后三个计数条件，未满足平均增益和配对数门槛。C2 相对 C1 的平均增益为 **+0.097406 pp**，且三个 seed 均为正，但这只能说明 history 输入比等容量的 horizon-only branch 更有效，不能证明它超过强 H0 基线。

## 决策

**停止 T2R history-horizon correction field 路线，不升级到 state conditioning、horizon gate 或更大 correction branch。** 这不是说 C2 完全没有信息，而是它在严格 outer LODO、等协议和强 H0 对比下没有达到预注册的稳定增益。继续扩大该分支会把一个相对 capacity control 的正结果误读成泛化架构增益。

当前证据支持的最强结论是：H0 direct anchored 仍是本协议下的稳健强基线；C2 的 history-conditioned correction 有相对 C1 的可重复差异，但不足以成为最终 CCFB 架构。最终创新网络尚未由该实验确立。
