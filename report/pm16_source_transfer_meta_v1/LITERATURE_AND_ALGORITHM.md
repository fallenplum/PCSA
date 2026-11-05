**本轮是已有元学习原则的受控迁移验证，没有预设原创网络。**

MLDG 将 source 划为虚拟训练与测试组，评价沿前者梯度更新后的后者风险；其目标对更新路径求导。原论文还用一阶展开解释有符号梯度内积。本轮保留这一风险方向思想，但把二阶路径限定在缓存历史特征条件下的预测头；编码器只接收普通 base 梯度。这不是全网络精确 MLDG。[AAAI 2018 原论文入口](https://ojs.aaai.org/index.php/AAAI/article/view/11596)；[作者论文方法与 Algorithm 1](https://arxiv.org/html/1710.03463)。

MAGNet 已研究容量、能量轨迹在工况变化下的泛化，并结合元学习和任务驱动训练；这些研究问题与本轮相关。[Energy Storage Materials 2024 原文入口](https://doi.org/10.1016/j.ensm.2024.103725)。官方 `data_provider/data_loader.py` 使用 Qd/Ed 历史，`exp/exp_main.py` 的训练过程克隆模型、以 `create_graph=True` 求梯度、函数式更新克隆体，再合并 support/query 风险反传。原代码的输入、分组和额外目标不能冒称本项目严格 VIQ-only 四域协议。[官方训练实现](https://github.com/Ruifeng-Tan/MAGNet/blob/main/exp/exp_main.py)；[数据接口](https://github.com/Ruifeng-Tan/MAGNet/blob/main/data_provider/data_loader.py)；[训练入口](https://github.com/Ruifeng-Tan/MAGNet/blob/main/run_meta_weighted_NCA.py)。

本次核对了原论文可访问方法/摘要与上述官方代码的相关段落，没有声称逐项复现其完整实验、所有补充材料或全部默认配置。官方仓库 main 的访问内容及文件哈希另存身份记录；未复制其数据、预训练权重或容量/能量输入到本轮。

|项目|原 MLDG / MAGNet 相关原则|本轮实际实现|
|---|---|---|
|虚拟迁移|source 内合成训练—测试差异|同一原 batch 的真实来源留出 DOM，和同样 B 大小的随机 MIX|
|模型|通用原则；MAGNet 另有其预测与任务驱动结构|原 PM16，100525 参数，新增部署参数 0|
|条件变量|按各自论文/代码任务定义|只读同次原前向的 K100 与 K40/60/80 summary，元项 detach|
|内层|在虚拟训练组评价更新|五个原头模块，共18953参数；SGD一步，alpha=.01，无Adam状态、无内层clip|
|外层|要求更新后的虚拟测试风险较低|原 full-batch base 风险，替换 B 的 head 梯度；encoder 保持 base 梯度|
|推理|DG不要求目标适应|原 PM16 单次预测，不读取目标来源、真实 SOH100 或未来长度|
|结论边界|已有元学习DG原则|不能重新命名为原创电池Mamba或完整MAGNet复现|

**梯度与归一化。**

对每个前缀分别使用合法 future/anchor 计数。A-inner 用 A 自身分母；B-full 的分子只取 B，分母保留原有效 batch 的该项计数。辅助权重仍为 .25，main→aux 的每微批随机顺序不变。

给定缓存 h，令 phi_fast=phi−.01 grad L_A_inner(phi)。头部目标等价于非负的 L_A_full(phi)+L_B_full(phi_fast)。实际程序使用 L_base + L_B_full(phi_fast;detach(h)) − L_B_full(phi;detach(h))，因此必须保留被减项的 head 梯度，同时不减掉原 B 对 encoder 的梯度。固定 h 的 head 梯度含 Hessian-vector 项；联合 encoder/head 的更新是明确的 block surrogate，不是全网络相同目标的精确元梯度。

一阶项为 −alpha〈g_B_full,g_A_inner〉，有符号风险方向可能有助于来源间迁移；若 B 风险梯度局部 Lipschitz，则二阶上界另含 L alpha²||g_A||²/2。它没有保证对未知目标有益，也没有把内部来源冲突变成已识别的电化学原因。

**匹配与随机流。**

successful_update 在分组中指本步之前已经完成的真实更新数，第一步取0，与辅助前缀原轮换一致。fold_index 按 HUST、RWTH、ISU_ILCC、MATR 为0–3；来源列表为对应 source-train 的固定排序九来源。MIX 用专用 NumPy SeedSequence([seed,20261106,update,fold_index])，不消耗全局 NumPy 或训练 Dropout 流。若两种分组中任何 A/B 没有 future 监督，两臂同样 base-only，不重抽 batch。

MIX只在成员选择上不按来源分组，B大小与联合skip仍借用了DOM分组，因此不是完全没有使用来源身份的控制。主比较隔离的是这种大小/支持匹配条件下的来源互斥成员划分作用，不能将其扩大解释为全部训练元数据的必要性。

**优势和风险。**

优势是保留部署网络及输入，以相同虚拟计算路径的 MIX 控制显式来源划分作用，并可直接验收二阶 head 梯度。风险是来源任务冲突、小来源分母不稳定、head 限定近似、source 选择与目标风险错位，以及共享 GPU 计算成本。来源ID只分训练组，不代表推理模型知道温度、化学体系或工况。正内积或 B 风险下降只描述登记 source 训练批，不能代替目标误差证据。
