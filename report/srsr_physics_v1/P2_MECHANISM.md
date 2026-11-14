# P2 真实选择算子与固定权重机制诊断

本报告生成状态为DONE_WITH_EVIDENCE。

所有性能值取自本次实际汇总。缺项保持待提供，阶段运行状态与科学支持分别记录。

## 信息预算与确认范围

输入为前100条保留记录的VIQ与point mask。新增48维由同一VIQ确定性计算，属于B级观测代理。它们增加表示与参数化路径，新增独立测量信息为0。

开发协议覆盖四个既有source-internal上下文及seed2024。十域LODO三种子确认只覆盖固定R2和source-only选出的一个P3候选，原R0登记复用30个模型，实际认证数见执行总账。其余结构的效果范围保持在四源域开发。

当前开发矩阵含R1普通融合、R3 FiLM、R4职责拆分及N1/N2负对照。单独NORM没有在本轮新增训练。旧NORM及72次完整因素实验保留其历史开发身份，当前嵌套匹配NORM比较仍缺证据。

新增训练登记总数为108，包括48个开发单元、30个固定R2确认单元和30个source-selected P3确认单元。90个目标评价单元由30个R0复用模型及两组各30个新增确认模型构成。实际完成数由执行记录提供。

种子固定为31415、2024、1234。十域及种子存在历史研发曝光。GO/NO_GO只作源域科学记录，用户已授权在正、零及负结果下完成全部阶段。

MAPE以百分数报告，收益为control减candidate的百分点差。MAE与RMSE使用native SOH小数。主聚合先平均同一电池的已拟合种子风险，再在域内按电池平均，最后域等权。

## 实际完成范围

| 项目 | P2_COMPLETE实际字段 |
| --- | --- |
| P2实际状态 | DONE_WITH_EVIDENCE |
| 登记模型数 | 20 |
| 实际完成模型数 | 20 |
| 失败模型数 | 0 |
| 累计梯度诊断失败 | 0 |
| 目标数组读取 | 0 |
| 新增优化更新 | 0 |


| 开发模型 | 完成checkpoint数 |
| --- | --- |
| R0 | 4 |
| R1 | 4 |
| R2 | 4 |
| R3 | 4 |
| R4 | 4 |


诊断对象为R0–R4在四个source-validation上下文的已选权重。选择子集、记录位置和干预规则由原锁决定。P2没有重新训练模型，也不在target实施额外干预。

## 行为与预测收益的对应分析

| 项目 | 实际字段 |
| --- | --- |
| 配对行为收益行 | 512 |
| 描述性关联分析数 | 64 |


关联解释同时考虑每个context的符号、支持数及配对预测收益。下表仅按summary实际提供的干预、兼容率、风险变化和描述性关联字段列出，缺项保持待提供。

全部已登记的正向、负向及无支持结果应以原聚合回执为准。固定权重替换可能产生分布外输入，干预敏感性用于刻画模型计算依赖。

- [行为与收益关联聚合](../../results/srsr_physics_v1/P2_BEHAVIOR_GAIN_ASSOCIATIONS.json)
- [P2完成回执](../../results/srsr_physics_v1/P2_COMPLETE.json)

## 真实算子与梯度的可写范围

实际Δ、B、C与15×15局部核对应SSD线性混合。Δ同时影响衰减和写入，B对应状态写入，C对应线性状态读出。D skip、z门、归一化和残差还参与完整block输出。核含有符号，概率解释缺少依据。

None梯度、非有限梯度与连接但为零的梯度分别保留。逐模型诊断登记前4、次4及重复前4的批次，下表按实际输入保留重复性状态。名义参数来自源码登记，各路径的非零标量数和有效梯度容量仍需对应切片回执。

Mamba-2提供结构化状态空间与序列混合的算子依据。参数或状态数值的电化学身份仍需本任务之外的独立认证。[Mamba-2论文](https://proceedings.mlr.press/v235/dao24a.html)、[固定官方实现](https://github.com/state-spaces/mamba/blob/v2.2.6/mamba_ssm/modules/mamba2.py)

## Source方向与机制准入

| 候选 | 对照 | MAPE收益pp | 不恶化上下文数 | 仅记录状态 |
| --- | --- | --- | --- | --- |
| R1 | R0 | 0.55800051 | 2 | NO_GO_RECORDED |
| R2 | R0 | 0.32320565 | 4 | GO_RECORDED |
| R3 | R0 | 0.059872571 | 2 | NO_GO_RECORDED |
| R4 | R0 | -0.16363714 | 3 | NO_GO_RECORDED |
| N1 | R0 | -0.66227744 | 1 | NO_GO_RECORDED |
| N2 | R0 | -0.094396691 | 2 | NO_GO_RECORDED |


源域预测方向、operator干预和描述性关联共同构成本轮证据。R2对R0的整体增量需与R2对普通融合R1的增量区分。四个上下文及同一开发种子的诊断覆盖有限，独立物理状态标签和跨种子机制复核继续作为未完成条件。GO/NO_GO仅记录。

## 全部固定干预与兼容支持

| 上下文 | 模型 | 干预 | 兼容电池 | 无法配对 | 兼容比例 | MAPE变化 | 核绝对变化 | 衰减绝对变化 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| outer_HUST__inner_ISU_ILCC | R0 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R0 | REF_FEATURE_TRAIN_MEAN | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_HUST__inner_ISU_ILCC | R0 | REF_FEATURE_DOMAIN_DONOR | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_HUST__inner_ISU_ILCC | R0 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.072991876 | 12.500065 | 0.040219944 |
| outer_HUST__inner_ISU_ILCC | R0 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.0044219589 | 0.76272262 | 0.0021476186 |
| outer_HUST__inner_ISU_ILCC | R0 | OPERATION_ABS_I_PLUS1SD | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_HUST__inner_ISU_ILCC | R1 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R1 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 1.7800127 | 0.21501636 | 0.012060999 |
| outer_HUST__inner_ISU_ILCC | R1 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.33620535 | 0.05501652 | 0.0035793002 |
| outer_HUST__inner_ISU_ILCC | R1 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.2891942 | 0.15673369 | 0.0072165949 |
| outer_HUST__inner_ISU_ILCC | R1 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.068060535 | 0.0084363218 | 0.00035728632 |
| outer_HUST__inner_ISU_ILCC | R1 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.0040600408 | 0.013154434 | 0.00048899661 |
| outer_HUST__inner_ISU_ILCC | R2 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R2 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.066528238 | 6.2980499 | 0.0083830317 |
| outer_HUST__inner_ISU_ILCC | R2 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | -0.015478746 | 2.4094278 | 0.0048643796 |
| outer_HUST__inner_ISU_ILCC | R2 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.27540845 | 13.24313 | 0.044030704 |
| outer_HUST__inner_ISU_ILCC | R2 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | -0.0083166948 | 0.99449538 | 0.0016670649 |
| outer_HUST__inner_ISU_ILCC | R2 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.010566004 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R3 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R3 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 2.2026655 | 0.15926306 | 0.007865975 |
| outer_HUST__inner_ISU_ILCC | R3 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.31181086 | 0.046546578 | 0.0026771332 |
| outer_HUST__inner_ISU_ILCC | R3 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.33765715 | 0.13448635 | 0.0044574265 |
| outer_HUST__inner_ISU_ILCC | R3 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.045804439 | 0.0078716655 | 0.00027171895 |
| outer_HUST__inner_ISU_ILCC | R3 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.015115215 | 0.015924845 | 0.00067884233 |
| outer_HUST__inner_ISU_ILCC | R4 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_HUST__inner_ISU_ILCC | R4 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.11131268 | 4.7060338 | 0.017376195 |
| outer_HUST__inner_ISU_ILCC | R4 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | -0.047402808 | 2.7462776 | 0.011761378 |
| outer_HUST__inner_ISU_ILCC | R4 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.04019747 | 13.345871 | 0.045147378 |
| outer_HUST__inner_ISU_ILCC | R4 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.0032281811 | 0.80693663 | 0.0021429556 |
| outer_HUST__inner_ISU_ILCC | R4 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.04118482 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R0 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R0 | REF_FEATURE_TRAIN_MEAN | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_ISU_ILCC__inner_MATR | R0 | REF_FEATURE_DOMAIN_DONOR | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_ISU_ILCC__inner_MATR | R0 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.27085551 | 3.6034926 | 0.011065736 |
| outer_ISU_ILCC__inner_MATR | R0 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.091917773 | 0.79948836 | 0.0012419415 |
| outer_ISU_ILCC__inner_MATR | R0 | OPERATION_ABS_I_PLUS1SD | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_ISU_ILCC__inner_MATR | R1 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R1 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.70510863 | 0.50124076 | 0.006043864 |
| outer_ISU_ILCC__inner_MATR | R1 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.16013401 | 0.12322772 | 0.0018457903 |
| outer_ISU_ILCC__inner_MATR | R1 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.11841911 | 0.94881566 | 0.0043539824 |
| outer_ISU_ILCC__inner_MATR | R1 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | -0.0051009366 | 0.31416347 | 0.00052062545 |
| outer_ISU_ILCC__inner_MATR | R1 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | -0.003983788 | 0.062737327 | 0.0005448842 |
| outer_ISU_ILCC__inner_MATR | R2 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R2 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.030437072 | 0.25039216 | 0.00099129182 |
| outer_ISU_ILCC__inner_MATR | R2 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.0023964915 | 0.086189558 | 0.00034056416 |
| outer_ISU_ILCC__inner_MATR | R2 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.25271209 | 6.5503913 | 0.016862393 |
| outer_ISU_ILCC__inner_MATR | R2 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.10259853 | 2.5659265 | 0.0016631767 |
| outer_ISU_ILCC__inner_MATR | R2 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.0043405302 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R3 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R3 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.62300977 | 1.3204986 | 0.0088608129 |
| outer_ISU_ILCC__inner_MATR | R3 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.062671614 | 0.38113966 | 0.0027900103 |
| outer_ISU_ILCC__inner_MATR | R3 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.18194569 | 1.3771555 | 0.007658059 |
| outer_ISU_ILCC__inner_MATR | R3 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.0092532573 | 0.38644326 | 0.0010983617 |
| outer_ISU_ILCC__inner_MATR | R3 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.026461997 | 0.30533398 | 0.0016030904 |
| outer_ISU_ILCC__inner_MATR | R4 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_ISU_ILCC__inner_MATR | R4 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.0011208281 | 0.1177013 | 0.00054196215 |
| outer_ISU_ILCC__inner_MATR | R4 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.00046237143 | 0.024933776 | 0.00024024174 |
| outer_ISU_ILCC__inner_MATR | R4 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.26403241 | 5.4720981 | 0.014166462 |
| outer_ISU_ILCC__inner_MATR | R4 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.10067194 | 2.0731294 | 0.0015386519 |
| outer_ISU_ILCC__inner_MATR | R4 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.0062238845 | 0 | 0 |
| outer_MATR__inner_Tongji | R0 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_MATR__inner_Tongji | R0 | REF_FEATURE_TRAIN_MEAN | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_MATR__inner_Tongji | R0 | REF_FEATURE_DOMAIN_DONOR | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_MATR__inner_Tongji | R0 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.71607766 | 25.882405 | 0.056692659 |
| outer_MATR__inner_Tongji | R0 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | -0.13744332 | 3.5618834 | 0.0051294046 |
| outer_MATR__inner_Tongji | R0 | OPERATION_ABS_I_PLUS1SD | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_MATR__inner_Tongji | R1 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_MATR__inner_Tongji | R1 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.48980451 | 0.12201279 | 0.0089517921 |
| outer_MATR__inner_Tongji | R1 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | -0.062369851 | 0.070100228 | 0.0042145067 |
| outer_MATR__inner_Tongji | R1 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.74868423 | 0.097889041 | 0.0060468952 |
| outer_MATR__inner_Tongji | R1 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.016524523 | 0.012553707 | 0.00039481593 |
| outer_MATR__inner_Tongji | R1 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | -0.0054321154 | 0.0087409236 | 0.00029306462 |
| outer_MATR__inner_Tongji | R2 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_MATR__inner_Tongji | R2 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.64545891 | 18.924436 | 0.020318549 |
| outer_MATR__inner_Tongji | R2 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.21326029 | 7.1551608 | 0.0088258151 |
| outer_MATR__inner_Tongji | R2 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.1199754 | 65.320885 | 0.073192992 |
| outer_MATR__inner_Tongji | R2 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.023593638 | 6.0164433 | 0.0050789923 |
| outer_MATR__inner_Tongji | R2 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.034003111 | 0 | 0 |
| outer_MATR__inner_Tongji | R3 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_MATR__inner_Tongji | R3 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.86301973 | 0.28516755 | 0.008070003 |
| outer_MATR__inner_Tongji | R3 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | -0.015121497 | 0.12643111 | 0.003895287 |
| outer_MATR__inner_Tongji | R3 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.49574698 | 0.082619271 | 0.0044518456 |
| outer_MATR__inner_Tongji | R3 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.0024520206 | 0.0075337158 | 0.00033656011 |
| outer_MATR__inner_Tongji | R3 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.026122132 | 0.028616357 | 0.00028633452 |
| outer_MATR__inner_Tongji | R4 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_MATR__inner_Tongji | R4 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.75209298 | 36.576206 | 0.069777369 |
| outer_MATR__inner_Tongji | R4 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | -0.060624219 | 26.833185 | 0.036869995 |
| outer_MATR__inner_Tongji | R4 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.4849535 | 86.193252 | 0.065081549 |
| outer_MATR__inner_Tongji | R4 | N_VIEW_DOMAIN_DONOR | 29 | 3 | 0.90625 | 0.10316336 | 10.37708 | 0.0040401033 |
| outer_MATR__inner_Tongji | R4 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.034223776 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R0 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R0 | REF_FEATURE_TRAIN_MEAN | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_RWTH__inner_Stanford_2 | R0 | REF_FEATURE_DOMAIN_DONOR | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_RWTH__inner_Stanford_2 | R0 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 2.5179353 | 25.791379 | 0.062701329 |
| outer_RWTH__inner_Stanford_2 | R0 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.097478819 | 3.8326271 | 0.0082890914 |
| outer_RWTH__inner_Stanford_2 | R0 | OPERATION_ABS_I_PLUS1SD | 0 | 32 | 0 | 待提供 | 待提供 | 待提供 |
| outer_RWTH__inner_Stanford_2 | R1 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R1 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 1.9214922 | 0.28963471 | 0.0083925025 |
| outer_RWTH__inner_Stanford_2 | R1 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.083721951 | 0.10737942 | 0.0031924305 |
| outer_RWTH__inner_Stanford_2 | R1 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.92450398 | 0.58984885 | 0.01560195 |
| outer_RWTH__inner_Stanford_2 | R1 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.19616096 | 0.054055832 | 0.0017928046 |
| outer_RWTH__inner_Stanford_2 | R1 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | -0.0019174756 | 0.024354362 | 0.00060091128 |
| outer_RWTH__inner_Stanford_2 | R2 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R2 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.71792508 | 9.9047727 | 0.044237001 |
| outer_RWTH__inner_Stanford_2 | R2 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.22157102 | 3.4429836 | 0.017244269 |
| outer_RWTH__inner_Stanford_2 | R2 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 1.8023819 | 21.088651 | 0.075686998 |
| outer_RWTH__inner_Stanford_2 | R2 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.13017064 | 2.2346542 | 0.0071766401 |
| outer_RWTH__inner_Stanford_2 | R2 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.014978693 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R3 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R3 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 1.5107198 | 0.37204284 | 0.0039958862 |
| outer_RWTH__inner_Stanford_2 | R3 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.3114628 | 0.12998542 | 0.0016420167 |
| outer_RWTH__inner_Stanford_2 | R3 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 0.85634428 | 0.27212731 | 0.0046374209 |
| outer_RWTH__inner_Stanford_2 | R3 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.15556993 | 0.044894753 | 0.00062466779 |
| outer_RWTH__inner_Stanford_2 | R3 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | 0.0020857482 | 0.029351138 | 0.00060636388 |
| outer_RWTH__inner_Stanford_2 | R4 | ORIGINAL | 32 | 0 | 1 | 0 | 0 | 0 |
| outer_RWTH__inner_Stanford_2 | R4 | REF_FEATURE_TRAIN_MEAN | 32 | 0 | 1 | 0.66672917 | 8.9089393 | 0.090605333 |
| outer_RWTH__inner_Stanford_2 | R4 | REF_FEATURE_DOMAIN_DONOR | 32 | 0 | 1 | 0.15184371 | 4.3642402 | 0.030796856 |
| outer_RWTH__inner_Stanford_2 | R4 | N_VIEW_TRAIN_MEAN | 32 | 0 | 1 | 1.1094533 | 16.12993 | 0.096271589 |
| outer_RWTH__inner_Stanford_2 | R4 | N_VIEW_DOMAIN_DONOR | 26 | 6 | 0.8125 | 0.13388591 | 1.5407439 | 0.0098936741 |
| outer_RWTH__inner_Stanford_2 | R4 | OPERATION_ABS_I_PLUS1SD | 32 | 0 | 1 | -0.038776618 | 0 | 0 |


## 算子变化与预测收益的全部关联

| 上下文 | 对照 | 候选 | 算子 | 可定义状态 | 系数 | 支持行 | 收益正电池 | 收益负电池 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| outer_HUST__inner_ISU_ILCC | R0 | R2 | retention_mean | DEFINED | 0.38261916 | 32 | 13 | 19 |
| outer_HUST__inner_ISU_ILCC | R0 | R2 | write_norm_mean | DEFINED | -0.37024029 | 32 | 13 | 19 |
| outer_HUST__inner_ISU_ILCC | R0 | R2 | readout_norm_mean | DEFINED | -0.27070652 | 32 | 13 | 19 |
| outer_HUST__inner_ISU_ILCC | R0 | R2 | kernel_frobenius | DEFINED | -0.19354372 | 32 | 13 | 19 |
| outer_HUST__inner_ISU_ILCC | R1 | R2 | retention_mean | DEFINED | 0.083907047 | 32 | 7 | 25 |
| outer_HUST__inner_ISU_ILCC | R1 | R2 | write_norm_mean | DEFINED | -0.31351625 | 32 | 7 | 25 |
| outer_HUST__inner_ISU_ILCC | R1 | R2 | readout_norm_mean | DEFINED | -0.19936211 | 32 | 7 | 25 |
| outer_HUST__inner_ISU_ILCC | R1 | R2 | kernel_frobenius | DEFINED | -0.18144157 | 32 | 7 | 25 |
| outer_HUST__inner_ISU_ILCC | R2 | R4 | retention_mean | DEFINED | -0.062790964 | 32 | 17 | 15 |
| outer_HUST__inner_ISU_ILCC | R2 | R4 | write_norm_mean | DEFINED | -0.15007931 | 32 | 17 | 15 |
| outer_HUST__inner_ISU_ILCC | R2 | R4 | readout_norm_mean | DEFINED | -0.42999151 | 32 | 17 | 15 |
| outer_HUST__inner_ISU_ILCC | R2 | R4 | kernel_frobenius | DEFINED | -0.46669252 | 32 | 17 | 15 |
| outer_HUST__inner_ISU_ILCC | R1 | R3 | retention_mean | DEFINED | 0.093060868 | 32 | 18 | 14 |
| outer_HUST__inner_ISU_ILCC | R1 | R3 | write_norm_mean | DEFINED | 0.30323662 | 32 | 18 | 14 |
| outer_HUST__inner_ISU_ILCC | R1 | R3 | readout_norm_mean | DEFINED | 0.27455978 | 32 | 18 | 14 |
| outer_HUST__inner_ISU_ILCC | R1 | R3 | kernel_frobenius | DEFINED | 0.38775763 | 32 | 18 | 14 |
| outer_ISU_ILCC__inner_MATR | R0 | R2 | retention_mean | DEFINED | 0.090954452 | 32 | 10 | 22 |
| outer_ISU_ILCC__inner_MATR | R0 | R2 | write_norm_mean | DEFINED | -0.34588555 | 32 | 10 | 22 |
| outer_ISU_ILCC__inner_MATR | R0 | R2 | readout_norm_mean | DEFINED | -0.23484755 | 32 | 10 | 22 |
| outer_ISU_ILCC__inner_MATR | R0 | R2 | kernel_frobenius | DEFINED | -0.11902769 | 32 | 10 | 22 |
| outer_ISU_ILCC__inner_MATR | R1 | R2 | retention_mean | DEFINED | -0.051866294 | 32 | 13 | 19 |
| outer_ISU_ILCC__inner_MATR | R1 | R2 | write_norm_mean | DEFINED | 0.12826749 | 32 | 13 | 19 |
| outer_ISU_ILCC__inner_MATR | R1 | R2 | readout_norm_mean | DEFINED | -0.33031324 | 32 | 13 | 19 |
| outer_ISU_ILCC__inner_MATR | R1 | R2 | kernel_frobenius | DEFINED | -0.38806162 | 32 | 13 | 19 |
| outer_ISU_ILCC__inner_MATR | R2 | R4 | retention_mean | DEFINED | 0.18787525 | 32 | 17 | 15 |
| outer_ISU_ILCC__inner_MATR | R2 | R4 | write_norm_mean | DEFINED | -0.13201244 | 32 | 17 | 15 |
| outer_ISU_ILCC__inner_MATR | R2 | R4 | readout_norm_mean | DEFINED | -0.14640779 | 32 | 17 | 15 |
| outer_ISU_ILCC__inner_MATR | R2 | R4 | kernel_frobenius | DEFINED | 0.071711618 | 32 | 17 | 15 |
| outer_ISU_ILCC__inner_MATR | R1 | R3 | retention_mean | DEFINED | 0.0051715399 | 32 | 12 | 20 |
| outer_ISU_ILCC__inner_MATR | R1 | R3 | write_norm_mean | DEFINED | 0.24166446 | 32 | 12 | 20 |
| outer_ISU_ILCC__inner_MATR | R1 | R3 | readout_norm_mean | DEFINED | 0.25102595 | 32 | 12 | 20 |
| outer_ISU_ILCC__inner_MATR | R1 | R3 | kernel_frobenius | DEFINED | 0.20391146 | 32 | 12 | 20 |
| outer_MATR__inner_Tongji | R0 | R2 | retention_mean | DEFINED | 0.18097788 | 32 | 14 | 18 |
| outer_MATR__inner_Tongji | R0 | R2 | write_norm_mean | DEFINED | -0.0085788659 | 32 | 14 | 18 |
| outer_MATR__inner_Tongji | R0 | R2 | readout_norm_mean | DEFINED | 0.041745586 | 32 | 14 | 18 |
| outer_MATR__inner_Tongji | R0 | R2 | kernel_frobenius | DEFINED | 0.010171029 | 32 | 14 | 18 |
| outer_MATR__inner_Tongji | R1 | R2 | retention_mean | DEFINED | -0.2643731 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R2 | write_norm_mean | DEFINED | 0.33158013 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R2 | readout_norm_mean | DEFINED | 0.14491513 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R2 | kernel_frobenius | DEFINED | 0.17010614 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R2 | R4 | retention_mean | DEFINED | -0.10942546 | 32 | 16 | 16 |
| outer_MATR__inner_Tongji | R2 | R4 | write_norm_mean | DEFINED | -0.13979598 | 32 | 16 | 16 |
| outer_MATR__inner_Tongji | R2 | R4 | readout_norm_mean | DEFINED | -0.56917227 | 32 | 16 | 16 |
| outer_MATR__inner_Tongji | R2 | R4 | kernel_frobenius | DEFINED | -0.46163159 | 32 | 16 | 16 |
| outer_MATR__inner_Tongji | R1 | R3 | retention_mean | DEFINED | 0.0086765173 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R3 | write_norm_mean | DEFINED | 0.25167837 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R3 | readout_norm_mean | DEFINED | 0.067337163 | 32 | 13 | 19 |
| outer_MATR__inner_Tongji | R1 | R3 | kernel_frobenius | DEFINED | 0.05306709 | 32 | 13 | 19 |
| outer_RWTH__inner_Stanford_2 | R0 | R2 | retention_mean | DEFINED | 0.32922563 | 32 | 21 | 11 |
| outer_RWTH__inner_Stanford_2 | R0 | R2 | write_norm_mean | DEFINED | -0.17807106 | 32 | 21 | 11 |
| outer_RWTH__inner_Stanford_2 | R0 | R2 | readout_norm_mean | DEFINED | -0.24486652 | 32 | 21 | 11 |
| outer_RWTH__inner_Stanford_2 | R0 | R2 | kernel_frobenius | DEFINED | -0.23156059 | 32 | 21 | 11 |
| outer_RWTH__inner_Stanford_2 | R1 | R2 | retention_mean | DEFINED | 0.14889611 | 32 | 15 | 17 |
| outer_RWTH__inner_Stanford_2 | R1 | R2 | write_norm_mean | DEFINED | -0.013801394 | 32 | 15 | 17 |
| outer_RWTH__inner_Stanford_2 | R1 | R2 | readout_norm_mean | DEFINED | 0.16581801 | 32 | 15 | 17 |
| outer_RWTH__inner_Stanford_2 | R1 | R2 | kernel_frobenius | DEFINED | 0.079432243 | 32 | 15 | 17 |
| outer_RWTH__inner_Stanford_2 | R2 | R4 | retention_mean | DEFINED | 0.0017780843 | 32 | 12 | 20 |
| outer_RWTH__inner_Stanford_2 | R2 | R4 | write_norm_mean | DEFINED | -0.046477935 | 32 | 12 | 20 |
| outer_RWTH__inner_Stanford_2 | R2 | R4 | readout_norm_mean | DEFINED | -0.021684179 | 32 | 12 | 20 |
| outer_RWTH__inner_Stanford_2 | R2 | R4 | kernel_frobenius | DEFINED | -0.018749758 | 32 | 12 | 20 |
| outer_RWTH__inner_Stanford_2 | R1 | R3 | retention_mean | DEFINED | 0.059213383 | 32 | 13 | 19 |
| outer_RWTH__inner_Stanford_2 | R1 | R3 | write_norm_mean | DEFINED | 0.43136385 | 32 | 13 | 19 |
| outer_RWTH__inner_Stanford_2 | R1 | R3 | readout_norm_mean | DEFINED | 0.1455883 | 32 | 13 | 19 |
| outer_RWTH__inner_Stanford_2 | R1 | R3 | kernel_frobenius | DEFINED | 0.058220702 | 32 | 13 | 19 |


## 固定梯度批次的重复性

| 上下文 | 模型 | 诊断失败数 | 重复梯度逐位一致 |
| --- | --- | --- | --- |
| outer_HUST__inner_ISU_ILCC | R0 | 0 | 是 |
| outer_HUST__inner_ISU_ILCC | R1 | 0 | 是 |
| outer_HUST__inner_ISU_ILCC | R2 | 0 | 是 |
| outer_HUST__inner_ISU_ILCC | R3 | 0 | 是 |
| outer_HUST__inner_ISU_ILCC | R4 | 0 | 是 |
| outer_ISU_ILCC__inner_MATR | R0 | 0 | 是 |
| outer_ISU_ILCC__inner_MATR | R1 | 0 | 是 |
| outer_ISU_ILCC__inner_MATR | R2 | 0 | 是 |
| outer_ISU_ILCC__inner_MATR | R3 | 0 | 是 |
| outer_ISU_ILCC__inner_MATR | R4 | 0 | 是 |
| outer_MATR__inner_Tongji | R0 | 0 | 是 |
| outer_MATR__inner_Tongji | R1 | 0 | 是 |
| outer_MATR__inner_Tongji | R2 | 0 | 是 |
| outer_MATR__inner_Tongji | R3 | 0 | 是 |
| outer_MATR__inner_Tongji | R4 | 0 | 是 |
| outer_RWTH__inner_Stanford_2 | R0 | 0 | 是 |
| outer_RWTH__inner_Stanford_2 | R1 | 0 | 是 |
| outer_RWTH__inner_Stanford_2 | R2 | 0 | 是 |
| outer_RWTH__inner_Stanford_2 | R3 | 0 | 是 |
| outer_RWTH__inner_Stanford_2 | R4 | 0 | 是 |


## 物理解释边界

physical_claim_blocked保持成立。真实时间、SOC、独立电化学状态和全队列传感器校准缺少闭合证据。选择核变化、梯度、正状态或低预测误差均无法单独补齐这些身份。

P3的λ、k、d及观测增益属于有效记录坐标下的模型量。参数与状态坐标存在尺度自由度。任何真实SEI厚度、LLI/LAM或化学反应速率结论均需独立观测与可辨识条件。

## 聚合工件与P0依据

本轮P0有23块原供应PKL的直接重建，以及576块prefix trace白名单重放。原PKL实际完整反序列化23次，特征计算只使用前100条保留记录。时间、温度和上游筛选限制继续保留。[P0复用与缺口](P0_REUSE_AND_GAPS.md)、[48维特征字典](P0_FEATURE_DICTIONARY.md)、[P0资格](P0_PHYSICS_READINESS.json)

20份历史扩展种子的原执行锁字节未找回，逐项数值合同重建与原锁字节身份需要分别登记。旧严格物理前100圈的全队列输入、标签与时轴重建仍未实现，对应16次严格比较保持未启动。当前108次研究使用既有保留记录合同。

- [完整中文报告](FINAL_RESEARCH_REPORT_ZH.md)
- [全部风险表](../../results/srsr_physics_v1/NATIVE_RISKS.csv)
- [全部配对比较](../../results/srsr_physics_v1/PAIRED_COMPARISONS.csv)
- [同电池近远端](../../results/srsr_physics_v1/SAME_CELL_NEAR_TAIL.csv)
- [实际计算成本](../../results/srsr_physics_v1/COMPUTE_COST.csv)

- [14上下文逐域资格覆盖](../../results/srsr_physics_v1/P0_FOLD_DOMAIN_FEATURE_COVERAGE.csv)
