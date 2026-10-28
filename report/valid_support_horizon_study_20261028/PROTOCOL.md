# V1.1匹配基线与跨度利用研究

本轮已授权24个从头训练配置，四context×两seed×N/A/D，统一80epoch/patience10及source-val native MAE选择。原P1 NO-GO不变。

先完成所有NN、Ridge、偏移与G/H选择并封存，再统一一次inner开发readout；无outer、第三seed、P2或新增架构。V1.1支持复用，原输入/标签/scaler/anchor/query不变，无旧终点后新增标签。

Ridge为6重选和6重拟合，校准8个标量、G/H各4个context，参数仅source验证，二seed共享参数但不平均预测。完整配置、Gram保护、平局和A/B/C出口均在执行配置与代码中预先固定。

源码与工件逐字节校验；每个神经单元完成后保存并推送匿名receipt，完整权重/训练历史/逐电池预测仅本地。失败保留身份和成本，允许同配置断点恢复，不以新增配置救线。
