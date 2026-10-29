# 内部SSD状态延续：方法边界与定向先例核查

**当前身份为受控诊断原型，`NOVELTY_NOT_YET_ESTABLISHED`。**P0不决定是否继续：按任务书完成缺失的GRU-B与SSMCarry/Bypass比较。没有把“首次电池Mamba”“稳定latent ODE”或“保存最终SSM state”作为原创主张。

## 第一性原理：必须区分的三个状态

1. 旧模型的z100是100个已观察token的masked mean pooling，维度64；旧Flow从它预测独立rate/drift，并不延续Mamba缓存。
2. 新候选读取最后跨记录Mamba2块实际选择性递推得到的S100，形状[8 heads,16 head features,16 state features]，共2048个数。原观测路径的输出、卷积、mask、LayerNorm与参数不因此改变。
3. 未来没有真实VIQ，候选不继续生成未来输入依赖的Δ/B/C。它冻结前缀条件，使用一个新的自治松弛头；不能称完整官方Mamba future-token更新，更不能称真实电化学状态传播。

原观测递推为S_k=exp(Δ_k A)S_(k−1)+Δ_k x_k⊗B_k，A_h=−exp(A_log,h)。本轮保留旧mask语义：缺失输入数值屏蔽、mask显式输入、残差输出屏蔽；内部norm/conv bias后仍可能递推。没有把缺失槽暗改为no-update，也不把这些槽解释为真实VIQ观测。

## 已登记的两个P2臂

按模型实现负责代理在首次P2训练前提供的固定设计，rank=1：z10064→32 GELU→520，其中8项生成正时间校准，另2×8×(16+16)项生成P与S∞的两个外积因子；外积除以sqrt(16)。新增驱动参数19240，原ISU层级Mamba134376，合计153616。正式锁和实际梯度验收仍须以模型文件与执行清单为准，注册参数相同不自动意味着有效容量或梯度路径相同。

- Carry：S_init=S100+P(z100)。
- Bypass：S_init=P(z100)。
- 两者其余模块、初始化、输入和训练规则相同。
- Λ_h=softplus(g_h(z100))*exp(A_log,h)>0，校准bias固定−2；tau=(query−100)/1000。
- S(t)=exp(−Λ*t)S_init+(1−exp(−Λ*t))S∞。
- 用合法观察得到并在未来固定的C100收缩S(t)−S_init，得到[8,16]，再经原最后块out_proj128→64，加回池化z100，进入原rate/drift/M/time读出与一次anchor-subtraction。未来不新增z门控/RMSNorm/D输入。

这是同观测预算下的函数路径差别，不是增加化学体系、温度或未来工况信息。联合训练后的编码器可能共同适应；Carry−Bypass检验该路径在指定架构中的增量，不能单独解释为所有Mamba记忆的普遍必要性。Bypass仍有原观测SSM编码、z100与C100，只移除实际S100的直接初始化路径。

## 可观测性与谱连接的限制

Λ在每head内是共享标量，C100在未来固定，因此有精确恒等式：

`(S(t)−S_init)·C100 = (1−exp(−Λ*t))*[(S∞−S_init)·C100]`。

所以该未来latent增量对完整2048状态的依赖，可等价压缩为至多128个C100收缩数、8个指数衰减模式；C100零空间里的状态分量不可被这个读出看见。该恒等式不意味着最终SOH只有8个指数：非线性读出与显式time仍能改变函数类。

这也限制故事表述：若Carry胜出，可能是实际终态经当前C读出的额外前缀特征有效，而非证明完整2048维状态都参与了未来推理。在观测块中，S100·C100已经对应终步SSD读出的一个分量；不能把其新读出路径包装成全新物理记忆理论。

Λ连接同一个A_log，但自由正校准可部分抵消该谱因子的变化，provided记录尺度也不是选择性Δ的物理时间。这个参数连接不是已识别物理谱的证据。固定context下的latent松弛具有常规自治半群性质；显式time依赖的SOH输出不继承同一半群、单调性或有界性。

## 截至2026-10-29的有限定向联网核查

本轮真实使用网页搜索并打开下列原论文/作者来源。不是穷尽检索，也没有声称访问Google Scholar完整结果。旧作者代码固定版本审查来自已归档的`report/mamba_prior_art/MODULE_LEVEL_AUDIT.md`；本轮没有重新执行作者训练程序。

|近邻与primary来源|已核实的重叠|本轮实质差别及未排除解释|
|---|---|---|
|[Mamba2，ICML2024](https://proceedings.mlr.press/v235/dao24a.html)、[原论文](https://arxiv.org/html/2405.21060v1)、[作者mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)|选择性递推、SSD双重表示、[B,H,P,N]缓存与step本已存在。作者源码返回final state并写入ssm_state。|暴露真实终态不是发明。本轮新增的是无未来VIQ条件下的特定自治初始化/读出对照；官方未来token step仍需要下一输入。当前dense O(L²)不冒充融合线性效率。|
|[Mamba3，ICLR2026原文](https://openreview.net/pdf?id=HwCvaJOiCj)、[arXiv](https://arxiv.org/html/2603.15569v1)|更丰富的离散化、复值状态跟踪及MIMO属于公开先例。|本轮仍是Mamba2实负谱、非MIMO原型；没有实现Mamba3，不能用其“先进性”替代本轮机制证据。OpenReview forum访问遇验证页，PDF/公开原文可检索。|
|[PhyMamba，2026-08-28预印本](https://arxiv.org/html/2608.27978v1)，§III/Algorithm1|六维aging表征调制下一Mamba的Δ，已有“早期信号→隐退化条件→内部更新”叙事。|其滚动100条历史到固定H多步与BoL100完整未来不同；本轮不提出新的aging-to-Δ模块，而比较实际缓存初始化。作者仓库仍UNKNOWN；不将预印本称已确认顶会接收。|
|[Latent ODE，NeurIPS2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/42a6845a557bef704ad8ac9cb4461d43-Paper.pdf)、[作者代码](https://github.com/YuliaRubanova/latent_ode)|从观测编码初态，再由固定连续动力学生成任意时刻轨迹，是成熟范式。|本轮把初态限制为实际Mamba2缓存加低秩补偿，并连接观测谱因子；这种约束的有效性待实验，不构成新的ODE定理。|
|[BatteryMFormer，KDD2026](https://arxiv.org/html/2605.27044v1)、[作者代码](https://github.com/Ruifeng-Tan/BatteryMFormer)|全轨迹预测、局部/跨记录双视图、条件query与轨迹记忆均有先例。|本轮没有在V1.1重训它；不能把历史适配负例当强原生竞争者已被击败，也不能直接比较不同标签/信息合同的发表分数。|
|[Li等，Applied Energy2025](https://www.sciencedirect.com/science/article/pii/S0306261925004337)、[作者实现](https://github.com/tingkai-li/empirical_early_prediction)|由早期特征预测经验函数参数，再生成容量轨迹已存在。|本轮latent状态与函数不同，但“参数化未来曲线”不是新范式。其Ah-throughput坐标与当前provided记录合同不同；同协议强适配仍未完成。DOI直开失败，出版社检索条目与作者README可核。|
|CellSSM：电池方法身份UNKNOWN|精确CellSSM/Cell SSM/battery/arXiv检索未认证电池论文；可核同名[2023细胞器运动R包论文](https://doi.org/10.1186/s13007-023-01038-6)。|不把生物细胞R包误当电池模型；未知不等于不存在，也不能以未搜到同名方法推出首次。|

## 优势、风险与进入论文主张的条件

优势是直接区分池化函数头、实际SSD终态路径与同信息强基线，并补上GRU-B。风险是八模式可观测读出的有限函数类、自由时间校准、编码器/读出共适应、小样本、旧开发暴露，以及现代强竞争者尚未做同合同训练。

旧M8在不同L标签/输入/OOF合同下未证明carry必要；不能直接否定本轮，也不能隐藏它。即便Carry超过Bypass，也须同时超过旧pooled Flow和Ridge RAW；MATR须同时超过Ridge S与RAW，且如实报告同电池近远端反例。真实SSM贡献、可用新预测器、外部范围与原创性是四个不同判断。

数学恒等式、公开先例与固定实现边界的置信度高；候选有效性、新颖性和物理可辨识性目前低/未建立。P0已完成、P1/P2/P3的实际结果必须由本轮训练与封存评分填入，不能在此预写成功。
