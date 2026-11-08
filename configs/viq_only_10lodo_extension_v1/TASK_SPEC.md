# 十来源 VIQ-only 四基线扩展固定协议

## 任务与输入

在原 576 块锂离子电池、固定十域 LODO、3407 与 2024 两种子上新增 PatchTST-VIQ、iTransformer-VIQ、CPMLP-VIQ、TimeMixerPP-VIQ。新增 80 个训练单元按种子、折、模型交错排列。保留原 100 个主评价单元，联合形成 180 单元，其中新训练 164 个、原复用 16 个。

完全复用原 source-train 与 source-validation 缓存、scaler、标签、point mask 和观测支持。输入仅为前 100 条提供记录的 VIQ 与 point mask，固定 query 为 101 至 5000 范围内的 128 个记录坐标。提供记录不等同于已认证物理循环。

## 固定预算与监督

PatchTST 使用原作者电池适配脚本，Adam 学习率 0.001，有效 batch 32、microbatch 16。iTransformer 使用原作者电池适配脚本，Adam 学习率 0.001，有效 batch 64、microbatch 32。CPMLP 使用原作者 Li-ion 固定选择表的架构、Adam 学习率 0.00005，有效 batch 32、microbatch 16。

TimeMixer++ 保留原作者多尺度混合主体，逐电池执行 FFT 与固定任务读出，Adam 学习率 0.001，有效 batch 512、microbatch 1。该预算是事先固定的 SOH 任务适配，公开来源未给出唯一电池任务官方预算。

四模型均 FP32、零 weight decay、constant 学习率、最多 100 epoch、least_epochs 5、patience 5。全有效 batch 的合法 query 与 anchor 分母分别固定，native-SOH 未来 query MSE 和 learned-anchor MSE 权重均为 1。四模型没有原生辅助损失或辅助前缀。

按 K100 source-validation native point-weighted MAPE 选模，update 0 不得入选。保留 INTENT 梯度日志、优化器、随机状态和 BatchNorm buffer 精确恢复。所有训练折使用同一预定配置，禁止目标域调参。

## 联合封存与评分

先核验原 84 个新训练与 16 个复用 source 选择封存，再封存新增 80 个 source 训练 receipt 哈希。联合状态必须达到 ALL_164_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED。在此状态前，扩展 test 数据入口拒绝访问。

评分先严格加载所选 checkpoint，再复现保存的 source-validation 预测，只有 source 回放一致后才加载本折 test。新增单元全部读取扩展私有 fits，不复用旧模型绑定。预测、逐电池误差与 checkpoint 保存在私有目录，公开工件只包含脱敏聚合。

## 统计与披露

沿用原协议的两个已拟合种子先做同电池风险平均，再做域内电池均值，最后十域等权。保留 native MAE、RMSE、电池等权和点加权 MAPE、逐域逐种子、原六窗口、近远端与 source 监督覆盖分项。原十域已有研发曝光，CALCE 和 UL_PUR 小样本风险保持披露。

原寿命标量或未来 VIQ 输出头已适配为 learned anchor 与 128 个 native-SOH query。该输出适配与 TimeMixer++ 固定任务预算必须在聚合结果中披露。
