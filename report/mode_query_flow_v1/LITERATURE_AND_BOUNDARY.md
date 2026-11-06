**本轮检验结构假设，不宣称新理论或已建立创新。**

已核验[CATS原文4.2节](https://arxiv.org/html/2405.16877v3)：未来位置相关可学习query读取历史key/value，跨位置共享参数并含query-adaptive masking。它已建立查询历史的近邻范式。本轮不复现其整网，不增加其masking；固定16个latent mode作为读取索引，以同索引Flow速率构造query，未来位置不进入reader。普通可学习查询STATIC是必要匹配控制。即使FLOW胜出，本轮仍不能排除普通样本条件化与优化路径解释。

[HiPPO，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/102f0bb6efb3a6128a3c750dd16729be-Abstract.html)研究给定历史权重测度下的多项式投影压缩。本轮只核验官方摘要中的方法边界，不导入其算子或声称本reader具有HiPPO的最优投影保证。任务的理想平方风险分解需要固定支持/分布，不证明新压缩比mean/last更充分。

[Laplace Neural Operator，Nature Machine Intelligence 2024](https://www.nature.com/articles/s42256-024-00844-4)的官方摘要说明以输入—输出极点/留数关系构造神经算子。直接页面读取受重定向限制，官方搜索结果提供摘要；本轮未精读其完整数学方法或复制官方实现。以预测时间尺度组织历史读取不能称为首次思想。

本轮源码路径与新层按给定公式实现，未使用上述论文代码替换冻结骨干。指数Flow、cross-attention、正弦编码均有成熟先例；暂定候选仅是预测参数条件化的初态构造。是否有价值需要实用性、联动增量与真实路径作用三个分别结论。注意力热图、半群性质、固定编码的Lipschitz界均不能替代预测证据或物理验证。
