# 已验证任务的下一步方法决策

本文件只使用已完成的 C-v1、Kim、Farasis 聚合报告与旧方法审查。未读取新逐电池标签、RAW、outer 或权重张量，未新增论文阅读、拟合或模型调用；不修改既有 STOP。

**结论：目前没有足够证据支持一个新的高级网络机制。下一项实际实验应先补 C-v1 的单点损失敏感性对照：原 BS_MLP、原信息与训练规则，仅将 query MSE 改为 query L1。** 它是强基线资格检查，不是创新模型、恢复旧候选的理由或投稿达标证据。根代理已同意另行预登记最多八次 source fit；本文件及身份核对不代表训练已启动。

## 从证据到决策

|已完成任务|可保留的证据|尚不能支持的结构解释|
|---|---|---|
|C-v1：同 S100 与 anchor|source 上 Ridge 最强；已暴露 inner 上 Transformer/TCN 总体优于 BS_MLP，但 MATR 与近端、固定记录偏移存在反例|不能由均值排名推出注意力或局部卷积必要；既有 NN 都用 query MSE 训练、dense MAE 选模，尚未核对同一直接函数类对损失的敏感性|
|Kim：给定操作计划|DI 对 GRU 点估计有利，但 38/72 电池改善及组 CI 未过旧门槛；末六槽有序计划相对 counts/current 有正点估计|不足以启动 DI 高级编码器、非交换传播或顺序模块；两族 CI 跨零，MLP 近端风险明确，TabPFN 也未补上高级机制证据|
|Farasis：提供容量、未知未来操作|IT 相对有限 H 的远端风险有稳定改善；近端变差；V 相对 IT 未过门槛|IT 仍可能携带设计、运行策略、覆盖代理，不能宣称识别了健康状态；V 阴性不支持复杂电压编码器，也不等于电压无信息|

旧 N6 的因子/形状外推、SAED3 的潜状态 SOH rollout、N46 的前缀辅助及响应外推，以及 M2/M3 的趋势—时距修正均已覆盖部分直觉。再次添加读出、门控、检索或生成支路，不能仅因模块更新而构成不同问题。EIS V1/V2 的真实资格失败也不能被另一网络解决：108 次正式拟合均未启动，且不继续 V3、删例或放宽门槛。

未知未来操作限制的是条件识别和干预解释，并不禁止按观测分布做边际预测；反过来，Kim 的已给未来计划也不能直接当成 C-v1/Farasis 的部署信息。健康状态是否唯一可辨识、信息是否有预测增量、简单函数是否足够、结构是否必要，是四个不同问题。

## 唯一建议的下一实验

保留原 C-v1、四任务、种子 42/3407、29,440 参数 BS_MLP、同 S100、同 z100、同初始化、128 个 query、原 mask、原优化器和 source-validation 选模。新增最多八次 L1 source fit，旧八次 MSE 不重训；实际复用前须核其冻结身份和保存制品。全部 source 单元完成后才统一评估已暴露 inner，outer 保持关闭。不能边看 inner 边改损失、训练长度或剩余任务。

唯一实质修改是原 runner 第 465 行的 `difference.square().sum()` 改为 `difference.abs().sum()`；分母仍为同一 batch 的有效 query 数，日志明确改为 query MAE encoded。其余不新增时距权重、域权重、损失混合、梯度缩放、LR 搜索或预测裁剪。

**优势：** 不增加输入或结构，能直接检验现有直接基线是否对点损失敏感；成本有界且旧 MSE 身份可复用。若 L1 明显改善，应先把相应收益归入训练目标/优化选择，避免让新网络承担尚未排除的解释。

**风险与解释边界：** MSE 和 L1 在理想无限数据条件下分别对应条件均值和中位数，但实际有限网络比较也改变梯度幅度及异常值影响，不能唯一归因于某个条件统计量。保留相同 LR 是实际算法对照，不是梯度尺度完全匹配。训练仍对有效 query 点求均值，而评分在插值后的 dense 支持上先等电池、再等域；原训练 mask 与评分的 `real_target > .01` 支持也不完全相同。因此不得称已完整对齐 dense MAE 或证明所得模型是 MAE 最优。

不显著差异不构成等价证明；负结果也不证明容量历史达到 Bayes 下界。正结果不能恢复 RAW、DI、V 或旧 adapter 的 STOP，更不能单凭降低指标宣布新颖性。两种子和反复开发的任务仅支持本合同内的开发结论。

## 旧身份复用核对与实现边界

精确元数据见同目录 `C_V1_BS_MLP_REUSE_METADATA.json`。旧执行锁 `configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json` SHA256 为 `488bb6e304fe26d88ffda3ada9aa828f3848f80f78e279c9084f064d9bcb2a54`，审查提交为 `18dc003c2fea2664b2485c15970ba190112cffa0`。原协议、准备脚本、runner 和模型源码当前 SHA 均与该锁相同；Python 3.11.14、NumPy 1.26.4、torch 2.4.1+cu121 的包元数据相符。

原入口为 `scripts/prepare_autonomous_capacity_baselines.py`、`scripts/run_autonomous_capacity_baselines.py`；模型为 `src/models/autonomous_capacity_baselines/model.py`。源缓存别名为 `HCLD_C_V1/{task}/{train.npz,val.npz,manifest.json,scaler.json}`，四个 scaler 当前 opaque SHA 与旧锁一致。私有旧制品位于 `.cache/autonomous_research_20261020/baselines/{unit}/`，公开收据位于 `results/autonomous_research_20261020/baselines/{unit}/source_receipt.json`。

|任务（unit 的 task 前缀）|种子|旧选中 epoch / 完成 epoch|旧更新数|
|---|---:|---:|---:|
|outer_HUST__inner_ISU_ILCC|42 / 3407|40 / 40；39 / 40|440 / 440|
|outer_ISU_ILCC__inner_MATR|42 / 3407|40 / 40；39 / 40|400 / 400|
|outer_RWTH__inner_Stanford_2|42 / 3407|40 / 40；39 / 40|520 / 520|
|outer_MATR__inner_Tongji|42 / 3407|35 / 40；40 / 40|480 / 480|

unit 完整命名是 `{task}__BS_MLP__seed{42|3407}`。八项均有 COMPLETE 收据，initial SHA 与旧锁一致，40 行 history 均有 shuffle-order SHA，0 retry、0 空监督跳过；旧收据记录的独立 checkpoint 重放差均为零。`selected.pt`、`last.pt`、history、replay 与验证预测包当前存在。**本次未打开 checkpoint/NPZ，也未重新计算其内容 SHA；其 SHA 是已绑定旧收据中的记录，不能当成新完整 preflight。** 新阶段 prepare 应完整复核相应内容及源 NPZ，不重拟合 scaler。

原训练为 AdamW lr=3e-4、weight_decay=1e-4、batch=32、max_epochs=40、patience=10、clip=1、CPU FP32、threads=1。每 epoch 在原 dense source-validation 支持上，以等电池/等域真实容量比例 MAE **严格降低**选 checkpoint；完全平局保留先前 epoch。每个种子用独立同 seed 的 `torch.Generator` 生成训练顺序。新旧应核实际共同 epoch 的顺序，不要求不同损失产生相同选中 epoch、早停点或权重。

置信度：现有制品身份及训练规则核对为**高**；损失更换能否改善风险为**未知、待实验**；目前足以立高级结构创新的证据为**低**。本报告没有新增架构候选或自动下一轮训练。
