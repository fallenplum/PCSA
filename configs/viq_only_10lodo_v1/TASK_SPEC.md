# SR-111 与强基线的十来源 VIQ-only 固定实验协议

## 本轮任务

在既有 576 块锂离子电池及原十折有序 LODO 划分上，比较 SR-111、Vanilla Mamba2-Flow、BatteryMFormer-VIQ、IC2ML-VIQ 与 CPTransformer-VIQ。输入为前 100 条提供记录 VIQ 和 point mask。标签、V1.1 观测支持、原 scaler、128 个 query 及 dense 评分坐标保持冻结。

五模型乘十折乘两种子共 100 个主评价单元。原四折 HUST、RWTH、ISU_ILCC、MATR 的两种 Flow 各复用两种子，合计 16 个。其余 84 个单元新增训练。原权重必须同时通过 checkpoint、输入、标签、mask、初始化、训练协议及 source 选模身份认证。

## 训练与监督

三种原生基线的每次前向 microbatch 固定为 128。BatteryMFormer 与 CPTransformer 的有效 batch 为 256，IC2ML 为 128。该设置在首次正式更新前通过 A6000 上的固定 source 样本验收，保留原生 BatchNorm 批大小。PM16 与 SR 的 microbatch 保持原来的 8。有效 batch、优化器和 epoch 上限保持各自登记值。

两种 Flow 从原认证未训练公共初始化开始，端到端最多 4000 次成功更新，BOTH K100 加 K40/K60/K80 轮换辅助，原训练批次、损失分母和早停逻辑保持固定。新 Flow 共 24 次，成功更新上限 96000。

BatteryMFormer 采用 AdamW、学习率 1.5e-4、全局 batch 256、FP16、300 epoch 上限和 patience 30。恢复与 memory alignment 辅助分别为 100 和 10。constant 调度下未启用官方配置中的 warmup 数值。

IC2ML 采用 Adam、学习率 1e-4、全局 batch 128、FP32、2000 epoch 上限和 patience 100。源历史 SOH 辅助权重为 1，官方 provided-record remaining-life 辅助权重为 0.5。该标量辅助仅对冻结规则下 428 块证据一致电池在各折 source-train 启用，单位为 100 条记录。其他电池继续保留主轨迹和合法历史监督。

CPTransformer 采用 Adam、学习率 5e-5、全局 batch 256、FP32、100 epoch 上限和 patience 5。native 模型均固定 K100，无辅助前缀。全局有效 batch 与 microbatch 分开登记。native 模型保留原生 source-only 辅助目标，主监督和部署信息预算相同。

所有模型均按原 K100 source-validation native point-weighted MAPE 选模，update 0 不入选。目标域评分仅在全部 84 个新训练与 16 个复用 source 选择封存后统一执行。任何新增辅助标签均不作为部署输入。

## 评价

主指标先平均同一电池的两个已拟合种子风险，再取域内电池均值，最后对十域等权。同步报告 native MAE、RMSE、电池等权 MAPE、point-weighted MAPE、逐域逐种子、原六窗口、同电池近远端，以及按本折 source-train 固定监督覆盖定义的有监督与无监督时距分项。

所有 128 个输出保留。source 监督缺口已经登记，不能依目标域支持删 query 或调整训练。全部十来源已有研发曝光。CALCE 仅 5 块、UL_PUR 仅 2 块，其等域权重须与电池权重结果并列解释。

## 保存与执行边界

新工件全部写入 E 盘本工作树。旧数据与历史研究目录只读。checkpoint、逐电池预测、标签、mask、私有定位和恢复日志留在私有目录。公开代码、固定配置、哈希摘要与脱敏聚合结果。

完成全部 source 训练、恢复和选择封存，再统一评分与独立数组复算。保留失败尝试、恢复更新、负向来源与近远端交换。不能将准备完成或部分训练当成本轮完成。
