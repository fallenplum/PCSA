# 训练、选模与评分支持影响

本表只比较目标支持，不计算预测排名。原 P1B NO-GO 保留，新增训练、重选、模型前向均为 0。

输入、anchor、scaler、固定 query 与各角色电池顺序保持原认证工件；保留点的 processed 标签值不变。有效监督哈希同时包含身份、坐标、mask 和被 mask 选中的标签，因此能识别仅移除监督点的变化。

|Context|训练 query 移除|source-val 点移除|inner 点移除|训练 query 支持域数变化节点|
|---|---:|---:|---:|---:|
|outer_HUST__inner_ISU_ILCC|0|4|11685|0|
|outer_ISU_ILCC__inner_MATR|0|4|7|0|
|outer_RWTH__inner_Stanford_2|253|1328|0|0|
|outer_MATR__inner_Tongji|253|1324|10|0|

## 复用边界

|分类|单元数|
|---|---:|
|RESELECT_OR_REFIT_REQUIRED_VALIDATION_CHANGED|24|
|REFIT_REQUIRED_TRAINING_TARGET_CHANGED|24|

## 终点后支持候选

在固定 cycle101–5000 内，原终点后的容量观测支持候选共 364585 点，涉及 474 块电池；其中固定 query 候选 9457 点。这些不是已恢复 SOH 标签，也未进入当前 V mask。

终点状态直接沿用冻结 record-local 审计的证据；不根据 processed 长度推断真实 EOL，不把未知终止原因解释为无信息右删失。

神经模型每单元只保留 selected 与最终 resume 两个状态及 selected 的 train/val/inner 预测；history 是聚合指标，不能据此重建全 epoch 的新支持排名。

Ridge 的认证 fit 工件保留九个 alpha 的全部系数。仅在训练 query 完全不变时，具备零重新拟合而重算九候选的能力；本任务未执行 alpha 重选。若训练 query 改变，N/A/D 和三组 Ridge 均需相同 context 的新合同重建。

优势：精确区分评分、选模与训练依赖，避免把全部工件作废。风险：原权重接受过旧支持监督；冻结权重敏感性结果不能替代已受影响合同的公平重训。未知容量语义保留为附加状态，不抵消已确认的监督变化。
