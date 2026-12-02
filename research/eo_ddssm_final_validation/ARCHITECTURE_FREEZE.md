# EO-DDSSM 最终验证架构冻结

## 冻结对象

- 仓库：`fallenplum/PCSA`
- 执行分支：`codex/eo-ddssm-final-validation`
- 基线提交：`713a476a91025ba8561a319aaa0ad923ecfcbb1f`
- 唯一冻结主模型：原始 EO-DDSSM `Route-10`
- 主模型可训练参数：`101459`（已独立复算）
- `lambda_V = 0`（不施加物理电压重加权损失）
- 输入契约：前 100 条循环 `VIQ` 物理通道与 point-level mask，禁止真实 SOH 历史与额定容量等非法推理输入；个体参考统计仅使用前 20 条循环
- 主结构：五维固定 Fick 扩散谱观测器 + 原有点级编码与有序汇聚 + 两层 64 维全耗散跨圈 SSM + 非对称路由（`anchor` 使用有反馈视图 `H1`，`change` 使用无反馈视图 `H0`）+ 原生六项时间基函数 `FutureReadoutHead`
- 训练配方：严格沿用 P1-B1 完整监督合同（K100 主任务 + K40/K60/K80 以 `0.25` 权重轮换辅助前缀，`FP32`、`TF32 off`、AdamW `lr=3e-4`、`weight_decay=0.01`、`effective_batch=32`、`microbatch=8`、`grad_clip=1.0`、`max_steps=4000`、`validate_every=100`、patience `10` from step `1500` min `2500`）
- 明确剔除分支：不使用 P1-B3 DDS、不使用 P1-B3/P1-B4 时间截断训练配方、不引入 `KRH-NoKnee`、`NoSin`、`LayerNorm` 或 `detach`

P1-B4 已完成原始 `Route-10`、`NoSin` 与 `KRH-NoKnee` 的两域双种子架构门控，本轮不再进行结构搜索、损失项调整、超参数搜索或 P1-B5。

## FreeSpectrum 消融边界

FreeSpectrum（准确名称为 `learnable ordered spectrum`）仅改变五维扩散谱的参数化：

- 保留旧 `fick_r` buffer 以维持控制组状态键审计兼容性；
- 新增 4 个全局标量参数 `core.intra_encoder.observer.spectrum_delta`，可训练参数总量由 `101459` 变为 `101463`；
- 固定基频模态 `mu[0] = FICK_MU[0]`，其余模态按正增量排序：`mu[i] = mu[i-1] + softplus(delta[i-1]) + 1e-6`，`r = (mu / mu[0]) ** 2`；
- 反向初始化 `delta` 使第 0 步函数与 `FixedSpectrum` 在数值容差内等价（前向最大差 `3.353e-08`）；
- 充放电两相共享同一有序谱，保持 `tau`、驱动项、反馈增益、骨干网络、优化器及学习率规则完全一致。

该消融仅检验“固定 Fick 模态比例”对 SOH 预测的边际价值，不能独立证明隐状态等同于真实锂浓度或电化学极化状态。

## 执行硬件与复现说明

- 本轮前检、12 个新增正式训练单元及全量 16 单元后封存评估均依据协议回退条款（远程服务器 SSH 认证超时）在本机单卡 **NVIDIA GeForce RTX 4060 Laptop GPU** 上按精确 `FP32`、`TF32 off` 执行（无任何降精度或批大小妥协）。
- `ISU_ILCC` 与 `MATR` 在 `seed=2024, 1234` 的 4 个 `Route-10-FixedSpectrum` 控制单元严格复用 P1-B1 在 **NVIDIA RTX A6000** 上已封存的正式 checkpoint（经源验证零泄漏复算与目标域复现核验，跨卡 FP32 归约序差异 `<= 4.09e-06` 个 MAPE 百分点）。
- 所有 12 个新增单元均经过源域严格复算验证（`max_independent_source_replay_diff = 0.0`），`FREESPECTRUM_PREFLIGHT.csv` 全部 12 项工程验收全部 `True`。
