# C：ShifTS 原文与官方代码审计

本轮实读作者 [arXiv v2](https://arxiv.org/html/2510.14814v2)；PDF共18页，核对第4页公式(1)、第5页(2)–(3)、第6页公式(4)/Algorithm1及附录E。第4、6页另渲染目视核对。官方代码固定为 [0589ecb8ed47623161253262b7970c31f771e002](https://github.com/AdityaLab/ShifTS/tree/0589ecb8ed47623161253262b7970c31f771e002)，本地实际读取11个文件，身份见 C_SHIFTS_SOURCES.json。不是电池论文，不是本轮性能复现。OpenReview遇到浏览器验证后使用作者公开版本；未把搜索摘要当全文。

## 公式、信息边界与必要假设

令历史为X^L、Y^L，未来外生变量为X^H，预测目标为Y^H。论文针对带外生特征的单目标时序预测。SAM对历史与未来拼接后的序列取L+1个长度H的切片，按每个外生通道的**全局可学习滞后权重**聚合为X^SUR。公式(1)依次softmax、按权重均值阈值稀疏和归一化；(2)形成代理监督；(3)预测该代理；(4)把代理MSE与目标MSE相加。

训练目标可写成：L=MSE(X^SUR, Xhat^SUR)+MSE(Y^H,Yhat^H)。最终目标由历史直接预测加上代理预测的聚合项，再逆归一化。Algorithm1明确：训练可使用源训练的X^H/Y^H，测试只需要X^L/Y^L。这里的未来信息是**训练监督**，不能在部署时把真实X^H塞进网络；也不能把预测的Xhat^SUR称为新增观测信息。

可迁移假设是：存在相对于任务更稳定、且从历史可预测的外生代理模式。论文的经验结果支持其所测数据集，不能证明任意电池RAW的未来表示满足该条件。只匹配均值/方差也不等于对齐完整分布。作者附录E明确缺少一般泛化误差保证；本审计不把SAM权重解释为已识别的电化学因果。

## 官方路径逐项核对

以下路径均位于上述固定commit，可将行号附加到GitHub链接复核：

| 组件 | 已读取位置 | 实际机制与边界 |
|---|---|---|
| RevIN | [exp/exp_causal_forecasting.py](https://github.com/AdityaLab/ShifTS/blob/0589ecb8ed47623161253262b7970c31f771e002/exp/exp_causal_forecasting.py#L16) L16–63 | 统计量只由传入历史x_enc计算并detach；输出逆变换使用同一统计量。不是跨电池/跨域统计对齐保证。 |
| 全局SAM | 同文件L71–108 | mask形状(L+1,C−1)，是参数而不是依赖每块电池输入的动态门；按滞后维softmax、稀疏、求和归一。代理真实目标来自包含未来的切片，但只作为训练损失目标。 |
| 推理路径 | 同文件L110–118、L165–204、L322–359 | foward_feature不读取其x_enc_all参数；仅对历史编码并预测代理和目标。测试加载器虽然仍返回未来切片，所审路径不把该张量用于预测。 |
| 双损失与优化 | 同文件L152–159、L232–298 | 主模型与mask分别Adam优化，损失为两个MSE。不能把两个优化器直接当作本项目等预算单次更新。 |
| 选模与暴露 | 同文件L206–209、L301–309 | 每epoch计算val与test；checkpoint依据val。不能说代码按test选中，也不能照搬这种每epoch暴露test的runner到PCSA。 |
| 窗口与尺度 | [data_provider/data_loader.py](https://github.com/AdityaLab/ShifTS/blob/0589ecb8ed47623161253262b7970c31f771e002/data_provider/data_loader.py#L737) L737–830 | causal数据集在源train时间段拟合StandardScaler，__getitem__返回全拼接滑窗切片及历史。是固定长度、密集标签时序；没有电池变长未来mask的原生合同。 |
| 验证loader | [data_provider/data_factory.py](https://github.com/AdityaLab/ShifTS/blob/0589ecb8ed47623161253262b7970c31f771e002/data_provider/data_factory.py#L28) L28–99 | val与train均shuffle/drop_last；PCSA需要保留完整电池支持，不能继承此设置。 |
| 基模型 | [iTransformer.py](https://github.com/AdityaLab/ShifTS/blob/0589ecb8ed47623161253262b7970c31f771e002/models/iTransformer.py#L51) L51–70；[PatchTST.py](https://github.com/AdityaLab/ShifTS/blob/0589ecb8ed47623161253262b7970c31f771e002/models/PatchTST.py#L75) L75–109 | 原内部norm/denorm注释掉，外部RevIN承担变换。把wrapper套在另一套仍归一化的模型上会改变路径，不能直接称为原样迁移。 |

代码的稀疏阈值采用严格大于均值，论文公式采用不小于。官方实现没有对零权重和设置防护：均匀logits的合成边界下，代理监督权重出现非有限值。此为所审版本的工程边界，不代表论文正式训练曾遇到该状态，更不证明其所有结果无效。

## 已实际运行的零训练复核

`python scripts/audit_research_review.py probe` 从哈希固定源码仅提取RevIN/Warpper两个类，使用确定性dummy forecaster；不导入官方实验入口、不加载数据、不构造optimizer。结果 C_SHIFTS_SYNTHETIC_CONTRACT_CHECK.json 已通过：

- 扰动包含未来的辅助张量，feature-only推理输出逐位不变；训练代理目标改变100个数值单位。
- 改变输入历史，返回的SAM权重不变，验证其为全局参数。
- 均匀logits暴露训练辅助目标的非有限边界；feature-only推理仍有限。

这是接口/数学检查，不是重新训练ShifTS，不是电池收益，也不能替代真实数据的可预测性检验。

## 与旧PCSA的实质差别及迁移结论

| 旧路线 | 关键区别 | 本轮结论 |
|---|---|---|
| N24前缀归一化/SAED自身参考 | RevIN是历史内实例尺度变换，SAM还有源真实未来外生监督；与同电池首五圈RAW参考不同。 | 归一化本身不是新贡献；其收益必须由同信息基线独立验证。 |
| N43固定RAW/OT探针 | ShifTS预测由历史与源真实未来X共同构造的代理，而非只对已观测RAW作距离融合。 | N43失败不否定所有代理，但也不提供电池代理可迁移的正证据。 |
| N45跨电池检索 | 无推理时future-value bank，无相似电池已知寿命输入。 | 不能用ShifTS为未过gate的检索特异性背书。 |
| N46前缀响应/PRFA/GLS | 其目标是源真实未来外生量的代理；不是用K<100短响应去求K100长期SOH残差。 | 若只将已有短前缀aux改名为SAM，没有证明新迁移假设；不重开N46。 |
| SMHT | SMHT直接监督未来SOH，并作输出坐标/损失约束，没有源未来RAW代理头。 | SAM与细节支持权重非同一机制；SMHT负结果不支持继续叠加它们。 |

**迁移判定：概念可研究，当前不具备直接立项证据。** 需先确认源未来外生量的真实可测来源、支持mask和因果前缀，再证明代理可从合法历史预测、对给定SOH的未来误差有增量。原论文没有这些电池证据。不能以其名称包装更大的adapter，不能在测试时使用真实未来RAW/控制计划，不能把代理精度等同于SOH远期收益。

优势：训练/推理信息分离明确，可提出有监督代理的可证伪假设。风险：代理误差传递、外生量源/目标关系变化、长时距缺标签、全局权重特异性不足，均未被本地电池证据解决。静态代码/合成接口结论置信度高；迁移收益置信度不足，本轮无新fit。
