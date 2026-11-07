# 机制与文献边界

## 结构依据

Mamba-2将SSM与结构化半可分序列混合矩阵联系起来。本文任务中的局部K展开沿用现有离散计算，选择投影切片分离本身不足以构成创新。共同I/Q尺度变换下的局部核不变性，是本轮针对固定参考规则与固定权重的推导，需要与实际风险增益分别核验。[Mamba-2，ICML 2024](https://proceedings.mlr.press/v235/dao24a.html)

RevIN对实例统计量进行移除与恢复。本轮N使用前20条Q观测跨度作为共同参考，保留V的原标准化，不对输出SOH反归一化，且SR保留R内容。两种方法的计算合同存在差别，实例归一化本身已有先例。[RevIN，ICLR 2022](https://seharanul17.github.io/RevIN/)

Non-stationary Transformers讨论过度平稳化造成信息损失，并通过去平稳注意力恢复信息。归一化可能移除有用信息是已有问题认识。本轮具体限制局部Δ/B/C的信息来源，必须通过NORM与FUSE控制证明其额外价值。[Non-stationary Transformers，NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4054556fcaa934b0bf76da52cf4f92cb-Abstract-Conference.html)

## 电池领域边界

SambaMixer已将MambaMixer用于电池SOH估计，并引入重采样及采样时间、循环时间相关位置编码。本文严格VIQ-only前缀到未来轨迹的协议，需要独立核对信息预算，不能将电池结合Mamba本身当作创新。[SambaMixer原论文](https://arxiv.org/html/2411.00233v1)

MambaSOH的出版页面标题已说明其双流Mamba与非均匀特征融合。当前检索可确认该先例存在，正文访问返回403，因此本轮没有据此声称其具体投影或归一化细节已完成精读。双流或双视图概念本身不构成新颖性依据。[MambaSOH出版页面](https://www.sciencedirect.com/science/article/pii/S2352152X25037363)

## 本轮可检验的范围

本轮优势在于同时对输入归一化、普通融合及局部选择计算依赖进行控制。风险是结构不变性与预测收益并非同一命题，两个种子及历史暴露四域也不足以建立未知来源保证。仅当预登记SR-111超过原PM16、NORM和FUSE，并保留逐域逐种子及近远端代价证据，才讨论其作为机制候选的价值。

文献边界与数学对应关系的置信度为高。方法新颖性和实际收益的置信度须由本轮完整结果决定。
