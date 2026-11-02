# SD-Flow：实现映射与主张边界

本文是执行前方法说明，不代表正式训练完成。实际完成数量、阶段触发和风险以封存收据及最终研究决定为准。

## 部署输入与逐层映射

唯一普通部署输入为固定前100条provided records的VIQ、point_mask、已知query坐标及固定cutoff。历史目标和数据集名称只在训练监督、划分和评分中使用。诊断入口的theta/identity覆盖仅供冻结干预，默认预测不调用它们。

|模块|实现|维度与作用|
|---|---|---|
|局部前端|复用B0 Frontend/StandardBlock(local=True)/cycle_projection|40→64 patch投影；相位内Mamba；132→64逐记录融合|
|M条件通路|原两层StandardBlock(local=False)|d64、expand2、state16、headdim16；每块28216参数|
|A条件通路|两层PreNorm因果MultiheadAttention与FFN|d64、4head、FFN88；每块28312参数；局部Mamba仍在|
|条件池化|有效均值与末有效记录拼接|128→64→16；全缺失有限零汇聚|
|动力学生成器|Generator|16→32→2r；lambda=softplus+1e-4，mu=tanh|
|观测与修正率|measurement/gain|64→r的tanh；[e,c,两相支持率]82→32→r；kappa=softplus+1e-4|
|历史状态|100步透明递推|s0=0；每个槽先Phi(.001)，再g(m-prior)，缺失槽仅传播|
|学习起点|anchor_head|[sK,c]→32→1；无真实SOH100|
|未来与读出|解析Phi与decoder|D仅接收r维状态；r→64→1；anchor+[D(s_n)-D(sK)]|

S直接复用同一Generator对象的输出，两个阶段梯度汇入同一Parameter。U保留两份独立活跃Generator，初始数值完全相同。该比较检验共享参数约束，参数数不同；不补死参数。公共模块按稳定名字派生seed，S/U公共参数及初值一致，训练顺序独立于dropout随机消耗。

K以后输入在进入前端之前置不可见；所有条件、参数和状态重新计算。e不加记录位置，条件通路加固定位置。c来自完整允许前缀，因此是离线前缀推断，不能称每个历史状态严格只依赖其当时观测。

## 先验与可证明范围

Phi是固定条件下对角仿射自治ODE的解析解。正速率和tanh均衡/观测值使状态更新保持凸组合；条件相同时具有半群关系与收缩性。条件二次目标可以解释给定gate的最优融合，但没有学习或认证真实协方差。输入改变时c、lambda和gate也改变，条件收缩不等于跨域SOH误差界。

lambda初值覆盖每1000条记录0.3–30，kappa约10，是注册工程选择。默认r16是容量，不命名为真实电化学阶数。状态和动力学参数存在坐标/表示非唯一性，不能命名LLI/LAM或宣称隐式物理机理已识别。

## 近邻原始方法与本轮差别

|原工作|已存在的思想|本轮实际比较|
|---|---|---|
|[RKN，ICML2019](https://proceedings.mlr.press/v97/becker19a.html)|高维因子化潜在空间中的预测、观测更新与不确定性|本轮无真实/显式协方差建模，S/U为自建观测器控制，不能称完整RKN复现|
|[Longhorn，ICLR2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee0e45ff4de76cbfdf07015a7839f339-Abstract-Conference.html)|从在线回归优化目标推导SSM递推|本轮只对给定正权重说明融合解，不继承原论文完整在线学习目标或语言模型主张|
|[KOSS原文](https://arxiv.org/html/2512.16723v1)|Kalman式选择、innovation与连续状态更新、谱微分及分段scan|本轮未实现其谱微分/innovation全模型，不能称完整KOSS复现或首次Kalman门控|
|[Mamba-2，ICML2024](https://proceedings.mlr.press/v235/dao24a.html)|SSM与注意力之间的SSD及高效算法|沿用仓库dense参考SSM，不实现官方fused kernel，不声称硬件线性加速|

以上身份与范围以实际读取的原始页面为依据；本说明不声称已逐公式复现上述论文。观测器、共享动力学和端到端参数辨识均已有先例，本轮候选主张仅限同一潜在坐标下历史观测推断与未来生成的共享约束是否有匹配预测增量。

## 执行条件与风险

服务器环境与旧C0的Windows/PyTorch2.4.1环境不同，冻结具体环境和合法source样本输出差值，不声称跨硬件逐位等价。P1只用K100；P2多起点额外访问旧合法早期起点监督，必须与相同额外监督的U比较。源验证选择用点加权MAPE，报告主指标为电池后域/context等权，两者分开。

优势是共享/非共享的明确控制、两个条件骨干及固定信息预算。风险是自治对角函数类可能不适合阶段转折、早期前缀辨识不足、正则化解释、活跃参数数差异、历史target曝光和四域样本限制。C0与新候选差异包含多个结构，不能作单层归因。继承上游相位mask的静态容量阈值限制，输入缓存身份相同不能认证整条上游绝无元数据。

完整原始数据和结果保留本地。服务器临时训练数据传输须有明确授权；SSH凭据只在连接进程内存中使用，不进入代码或报告。
