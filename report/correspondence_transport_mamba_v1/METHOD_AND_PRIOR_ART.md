本轮验证跨记录局部对应是否有助于搬运选择性SSM记忆，候选名CT-Mamba。不将方案称为已证实原创网络。

严格部署输入为最早100条provided records的VIQ及point_mask；不输入SOH、工况、温度、材料、来源ID、寿命或未来长度。原PM16局部Mamba前端、全局历史Mamba及Flow后端保留。15个局部存储区间的token只计算一次，旁接共享参数区域递推，最后与全局128维summary零初始化融合。三网络均重新训练、使用同一原BOTH损失与选模预算。

FULL/FEAT为126297参数，NODISP为126265参数；32个差异来自真实删除显式位移输入列，不能称严格等容量。FULL与FEAT结构和初值相同，仅状态传输算子不同；三臂公共张量相同，NODISP投影从FULL删除索引67列。所有其余新张量保持一致。

原认证scaler为CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1，按battery/provided_record/phase/storage_point统一估计三通道尺度，point_index_specific=false、零方差scale=1，因此匹配直接复用其输出，不额外拟合新scaler。每折认证和缓存哈希进入锁。匹配只读取raw及point_mask，P0缓存生成不解码SOH或未来支持。

固定带宽3、位置代价0.25，压缩有效patch列表但保留原索引代价，经典最短单调路径，固定破平次序；无完整带内路径时只保留双方有效的同索引连接。行归一化不保证列和1，一对多行平均是近似。k与k−1同电池同phase，缺失状态清零，不跨相位搬运；无曲线变化及相同支持应精确identity。

|原始来源|核对内容与边界|本轮区别|
|---|---|---|
|[BatteryMFormer，KDD2026](https://arxiv.org/html/2605.27044v2)，3.1与附录B|已有双视角和SOC局部跨圈演化；SOC依赖额外计算定义|本轮存储位置不命名SOC，检验对应改变隐藏记忆连接|
|[Soft-DTW，ICML2017](https://proceedings.mlr.press/v70/cuturi17a.html)|经典DTW有序路径及可微软化；本轮只使用经典最小路径|W固定、无梯度，未采用soft-DTW新损失|
|[TrajGRU，NeurIPS2017](https://arxiv.org/html/1706.03458)，3.3|已有warp历史隐藏状态再递推|本轮是输入固定有序对应与区域选择性SSM，不能称首次记忆搬运|
|[AlignMamba预印本](https://arxiv.org/html/2412.00833)，3.2–3.4|OT局部对齐、MMD全局对齐后Mamba融合|不是只对齐特征后扫描，而是比较相同特征下W是否传输历史状态|
|[SambaMixer](https://arxiv.org/abs/2411.00233)|已有电池Mamba及重采样相关方法|电池Mamba及双路径本身不构成新颖性|
|[Functional Registration and Local Variations](https://arxiv.org/html/1702.03556)|相位/幅值可辨识需要额外条件|工程对应不等于唯一物理变化|
|[AP-FAE预印本](https://arxiv.org/html/2609.34207v1)|已有幅值/相位的分离表达|显式位移通道不是首次语义分离|
|[STAR-Mamba作者预印本](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7025867)|任务书已提示DTW/IC与Mamba组合；完整层设计仍需可获取全文核验|本轮不声称排除其全部可能重叠|

本轮在线核对了前四项主要算子原始页面，并核对SambaMixer摘要、Functional Registration的可辨识性陈述及AP-FAE框架与摘要。STAR-Mamba原始页面返回403，未取得完整层设计；不冒称已逐层复现全部官方代码。候选差异仅是严格VIQ前缀下，同结构控制对应特征与历史状态传输，并检查显式位移的条件增量。训练结果和原创性判断是两项不同证据。

优势：原预测后端、原监督和严格输入不变，可直接检验具体传输层。风险：对应可能追随工况或噪声，一对多平均可能扩散记忆，额外区域参数也可能解释收益，且显式递推与15²匹配没有端到端fused线性复杂度或提速保证。
