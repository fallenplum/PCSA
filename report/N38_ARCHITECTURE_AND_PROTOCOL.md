# N38：层级多尺度输入编码器筛选

## 任务与对照

父提交为 PCSA N37 `c4422c78fd9e4bc27bd4dc722094a0c14ad39894`。保持 BatteryLife 数组、原标准化、RAW+SOH 输入、K=100、LODO、完整未来 SOH 计分与原预测损失。既有六 baseline 与 N37/以前结果保留。本轮只替换 SADT 输入编码器，保留原 4 层 Transformer、128 维 token、masked mean pooling、128-query direct head 及 SOH100 anchor。四个开发任务是 outer/inner：HUST/ISU_ILCC、ISU_ILCC/MATR、RWTH/Stanford_2、MATR/Tongji；结果属于 source-internal held-out dataset，外域 test 不用于筛选。

## SADT 局限与设计假设

原编码器依次为 Conv1D(4→32,k9,s4)、Conv1D(32→64,k7,s4)、AdaptiveAvgPool(8)、Linear(512+3→128)。原始单点感受野在第二卷积后约为 33 个输入采样点，随后每圈压为一个 token，再做跨圈 attention。结构能处理全局历史，但没有在圈内局部信息压缩前显式维护不同感受野，也没有局部曲线区段与短、长循环分辨率间的交互。信息损失与收益均为待实验检验的假设；原网络并非“没有全局建模能力”。

## 文献结构参考与借鉴范围

- [ModernTCN 论文](https://openreview.net/forum?id=vpJMJerXHU)及[官方 Block 代码](https://github.com/luodhhh/ModernTCN/blob/main/ModernTCN-Long-term-forecasting/models/ModernTCN.py)：参考 depthwise temporal filtering 与 pointwise/channel mixing 解耦；本轮重写小型多核残差块，不移植整网、BatchNorm 重参数化或 RevIN。
- [TimeMixer++ 论文](https://arxiv.org/html/2410.16032v1)：参考细到粗、粗到细跨尺度交互与适应融合。电池的 curve sample × observed cycle 是既有输入几何，不假设周期或采用 FFT time imaging，也不引入多预测头。
- [TimeBridge 论文](https://arxiv.org/html/2410.04442v3)：参考下采样表示扩大上下文。这里采用固定 mask-aware pooling 与可学习线性尺度传递；没有声称学到经济学 cointegration。
- [BatteryMFormer 论文](https://arxiv.org/html/2605.27044v1)：参考在曲线局部区段保留跨圈演化信息。本轮沿用原缓存坐标，称“曲线区段”而非实测 SOC；没有 trajectory prototype memory、aging-condition decoder 或新条件输入。

相对既有 N35 局部 TCN，本轮在全圈编码前并行不同感受野、固定区段身份，并在多循环分辨率间双向交互；能否称有效创新由 A2 vs A3 与多种子结果决定。

## 张量与数学结构

输入 X∈R[B,100,4,300]，P∈R[B,100,3]；P 保持原 N1A-V4，非 SOH 特征置零。mask∈{0,1}[B,100]。第四曲线通道是既有归一化采样坐标。

共同新 stem：Conv(4→32,k9,s4)→[B×100,32,75]。

A1 两个圈内残差块，每个块分别执行 DWConv k∈{3,7,15}，concat→pointwise(96→32)，配合 channel FFN 32→64→32 与 LayerNorm。记

`U' = LN(U + PW([GELU(DW_3(U)),GELU(DW_7(U)),GELU(DW_15(U))]))`，

`U'' = LN(U' + FFN(U'))`。

区段池化至8点→[B,100,8,32]，保留 flatten 区段顺序与可学习 position。A1 随后 flatten→concat P→Linear(256+3→128)→LN→GELU，输出[ B,100,128 ]。

A2 在 A1 区段张量上构造 `Z_l = Pool_mask(Z,f_l)`，f={1,5,20}，得到[B,100,8,32]、[B,20,8,32]、[B,5,8,32]。每尺度在循环轴做 DWConv k5 与 pointwise FFN，理论覆盖约5、25、100圈。空区间始终 masked，不用未来数据。

细到粗：`Z_(l+1) ← Z_(l+1) + W_down,l Pool(Z_l)`；粗到细：`Z_l ← Z_l + W_up,l Interp(Z_(l+1))`。用线性插值恢复100个观察位置：`U_l = Up(Z_l)`。可学习融合为

`π = softmax(W_g[U_0,U_1,U_2])`，`Z = LN(Z_input + Σ_l π_l U_l)`。

π∈R[B,100,8,3]，不是固定1/3；selected checkpoint 在 source-validation 上保存各尺度 gate mean/std。flatten与同A1投影输出[B,100,128]，接原Transformer和direct head：`Yhat = SOH100 + D0(masked_mean(H))`。

A3 与 A2 相同交互图、宽度、FFN和头；圈内三分支均k9，循环三分支均100位置/5圈卷积，不做尺度下采样。是相同局部感受野的重复分支单分辨率控制，编码器参数量与A2差128，必须低于0.5%，不会通过闲置参数凑预算。

## 训练与推进规则

seed2024先完成全部16个fit。全cell AdamW lr3e-4、weight decay1e-4、batch32、40 epochs上限、patience10、clip1、原masked query MSE、相同训练样本顺序、原 source-validation decoded全未来macro MAPE选checkpoint。预算上限一致，early stopping实际epoch数可能不同；记录总/epoch时间、参数及显存。

有潜力方案要求相对A0 mean gain≥0.05pp、至少3/4域正向、最坏域增益≥−0.25pp；A2还要求优于A3 mean≥0.03pp、至少3/4域正向。符合者补seed42、3407和两个原有source-internal任务。没有方案通过时，允许一轮针对性encoder改进及其单尺度匹配控制，在训练前明确改动和局限；不自动改输入、loss、decoder或物理机制。

## 优势、风险和创新性边界

优势：圈内、跨圈两轴的明确层级交互；输出兼容原SADT；参数控制与selected gate行为支持归因；直接训练并保留负结果。

风险：pooling可能抹平局部变化；多尺度可扩大域特征的负迁移；卷积与Transformer重复建模可能无收益；保留原direct head不代表改变head训练梯度。开发域已多轮研究，单种子不能确认新架构，论文级判断需独立外域及六baseline同协议对比。本轮不会把新的内部域数字与旧主表混排。
