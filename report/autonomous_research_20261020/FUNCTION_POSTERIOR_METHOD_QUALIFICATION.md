# 稀疏观测后的函数后验：有限原文与实现资格

2026-10-21。范围：最多2篇正式候选、1篇精读、5个官方核心源码；无权重、数据集、作者程序执行、模型调用、拟合、旧实验改动或Git操作。**结论：保留函数空间后验作为问题语言，但本次所选FVIMC不晋级为具体新网络或训练立项。** 理由是其贡献针对后验近似，而不是已经核验的“近端个体化、长期回归群体”约束；公开代码也有必须区别处理的信息边界。这不否定四诊断→提供容量ratio这一合法预测任务，也不以电化学因果或独立健康真值作为预测立项前提。

## 候选、身份与读取范围

|候选|正式一级来源|本轮处理|
|---|---|---|
|Wu/Xuan/Lu：Bridging the Gap between Variational Inference and Stochastic Gradient MCMC in Function Space（FVIMC）|[ICLR 2025正式页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/99f139d3484c548a1586f342d635dd43-Abstract-Conference.html)、[正式PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/99f139d3484c548a1586f342d635dd43-Paper-Conference.pdf)|唯一精读：主文§2–3及§5.1、附录B相关推导/C算法/D变换/E实验设定；目视PDF第4、7页公式及合成曲线图。没有独立验证全部定理或复现实验。|
|Wang/Zhao/Bonilla：Rényi Neural Processes|[ICML 2025/PMLR267正式记录](https://proceedings.mlr.press/v267/wang25ew.html)、其链接的[官方仓库](https://github.com/csiro-funml/renyineuralprocesses)|仅正式身份、摘要和官方code入口；摘要讨论条件prior/posterior耦合与Rényi目标，未精读正文/代码，不能据此断言其全部迁移能力。未增加第三候选。|

FVIMC官方代码取自会议页直接链接的[Supplemental ZIP](https://proceedings.iclr.cc/paper_files/paper/2025/file/99f139d3484c548a1586f342d635dd43-Supplemental-Conference.zip)，不是未固定的第三方重写。论文28页、10,187,783B、SHA256 `9a5729cf6e36e3ee76d4f5231a520ae7349b8edb74150ae3e6be007cd55bfbac`；ZIP73,800B、SHA256 `8dc0aaf401de578734597dbd3a17c0cc21f88b84a66f8973d802d09e74693c3e`。以会议制品字节身份固定，没有伪造Git commit。先列中央目录，再只解码下表5文件；ZIP目录仅代码，没有权重/数据成员。

## 实际机制与未来信息边界

其基础对象是函数分布：`P(df|D) ∝ p(Y_D|f(X_D)) P0(df)`，再对查询x积分，而不是固定预测后附加一个确定性校准头。V阶段优化函数空间变分目标；M阶段由上一阶段初始化作函数梯度采样；T阶段用可逆变换把样本对应为显式分布，以便下一轮V阶段继续。实践V目标由负对数似然、函数分布W1项和方差匹配项组成；T使用坐标相关bias网络及仿射/tanh等可逆形式。关键是后验推断方式，不是flow-matching时间预测器。正式公式见[主文Eq.1、3–9及p6](https://proceedings.iclr.cc/paper_files/paper/2025/file/99f139d3484c548a1586f342d635dd43-Paper-Conference.pdf)。

正式合成例在两个区间各取10点；评价包含中间空缺和边缘外侧，故不是只有context内部插值，但也不是严格左侧四点预测长期右尾。它依赖预训练RBF-GP函数先验，未给出群体条件化长期收缩保证。[§5.1、Fig.1及Appendix E](https://proceedings.iclr.cc/paper_files/paper/2025/file/99f139d3484c548a1586f342d635dd43-Paper-Conference.pdf)

对于本任务，已知固定未来日坐标可以出现在measurement set，用先验抽样/正则化并不等于偷看未来容量。真正必须限制的是未来标签或查询集合驱动的缩放。理论算法仅需D的已观测标签及函数先验，不要求测试时逐步取得真实未来容量，不要求完整真实函数作为元训练样本；代价是每个回归数据集运行多阶段优化/采样，并非训练一次后四点context的免优化摊销接口。论文的20点例不能证明四点下性能或后验校准。

## 官方实现逐路径核对

|固定源码|SHA256|实际检查及边界|
|---|---|---|
|`code/toy-fvimcloop_multiflow.py`|`f10caff5f50033a371273a06a2f4fe4c3e8a305960ba04133157bf043559bb54`|两层100宽tanh BNN；§934起V阶段、§1111起M阶段、§1427起T阶段及后续循环。不能把所有名为prior的对象混为同一条路径，详见下文。|
|`code/bnn_vimc.py`|`8fa15ccf6a0721516966ed614705b660d96ee7d3b329610ce8c21ff3e60bc079`|BNNMLP重参数化权重采样；BNN/BNNMC/BNNF及其三层实现、函数样本接口。读取关键类，不认证未运行的采样收敛。|
|`code/utils/gp_prior.py`|`20a6e72a49de8308f8bac0bace7210870a97902014594157919e2705c588cf37`|GP为LinearMean+scaled RBF。所供采样函数取协方差对角后乘uniform随机数再加mean，既非全协方差联合高斯抽样，也未以标准差乘标准正态；不能据此声称已重现理论GP函数分布。|
|`code/utils/kernels.py`|`af569ad381dc8403678bf26a0002a74be93bb708ecefe42e7b48a52da9bf6e3f`|另有TensorFlow/gpflowSlim kernel wrapper；所审toy/UCI主路径直接用GPyTorch，不能把该wrapper误认作其实际RBF实现。|
|`code/regression-fvimc.py`|`7c733dd5f853e90a483066bd2e0da971262f0dd2ac607872129cee079b543824`|两层10宽tanh；UCI回归实际prior的数据流不符合我们仅source/context标签预算，见下。|

**必须区别的三项事实：**

1. **Toy存在test-label预拟合块，但不应误判其最终数据流。** L143–160取得test样本；L234–264以test x/y拟合`prior`。然而L332–364另用train x/y拟合`prior2`，实际V/M及后续循环L937/952/1126/1617/1636/1850使用的是`prior2`。所以不能声称该toy最终预测必然依赖前一个test prior；脚本仍不适合原样进入我们的0 heldout-target访问路径。它也计算额外坐标的合成truth数组，但已查对应变量只在构造/注释出现，不能把“计算过”当作已进入最终训练目标。
2. **UCI是更直接的边界冲突。** regression L136/146–149定义train/test，L177–207对test x/y优化GP；该同一`prior`继续流入L399/410的函数/方差匹配、L551及L1038的M阶段。对于我们的预测合同，这是测试标签影响估计的有效路径，不能当作只见context的可部署实现。证据只指向此会议补充快照，不足以断言正式论文所有实验实际如此运行、论文主张整体无效或作者动机。
3. **缩放与代码完整性有限。** toy L139–145的显式均值/std来自train，不是test或query极值；实际主体又使用original坐标。L191等固定[-1,1]无标签measurement坐标不属于未来标签泄漏。UCI的`uci_woval`数据/缩放helper不在此次5文件读取范围；包中央目录也未提供所import的`data`与`wasserstein_prior_match2`模块，裸`gp_prior`与utils下文件还有导入路径差异。因此未认证完整数据预处理和可直接运行性，不扩大到第6源码弥补，也不把下载称为复现。

源码的实际V阶段使用样本逐元素绝对差均值，再加似然MSE及方差差；这不能无附加假设就等同于已精确求解函数分布W1。M阶段所供离散优化和噪声系数也不能自动继承论文渐近SDE结论。上述是实现与定理之间的范围限制，不是一次未执行实验的性能判决。

## 与现有方法的实质区别及立项决定

- **与层级GP：** GP在既定均值/协方差及参数条件下直接计算函数后验；FVIMC用BNN及变换表达更复杂的近似后验，主要增加推断表达与成本，不自动发明更合理的日历先验。我们的已完成GP还不是“远期必回人口mean”的控制：锚定差分核在h趋远时通常留下与起点相关的非零项。参见[已保存解析边界](ANCHOR_DIFFERENCING_INTERPRETATION.md)。FVIMC本身没有消除这个区别，也没有保证某个bias网络在远期归零。
- **与Neural Process：** NP通常以许多任务学习context到预测分布的摊销映射；这里核心是对当前D多阶段推断。两者都不能仅靠“输出概率”证明长期适用；需要核对函数prior、context支持、目标及posterior估计，而非换一个不确定性术语。
- **与旧PCSA时距修正/参考readout：** 真正的分布级推断与确定性修正头不同；但若只抽出坐标bias网络，加到已有预测上而不保留函数分布、推断目标和先验解释，就没有迁移该文核心，也不足以区别既有时距修正。简单把输出修正乘一个随h衰减的门亦非本论文所解决的问题。

**可迁移但尚不具原创性的单一思想**是：把个体四观测用于函数后验更新，并在事前固定日历域上明确约束它与source群体函数先验的关系，分别声明h0锚定与长期行为。优势是能在合法坐标、不见个体未来标签时表达相关不确定性；风险是普通层级GP/函数空间VI已覆盖这条思想，更灵活后验可能增加而非降低远期风险，先验失配也不会被更精确的推断自动修复。FVIMC的V/M/T混合并没有直接证据表明它解决本轮近远期权衡，不能仅因新或复杂而晋级。

本轮因此**不创建新模型、训练矩阵或基于val误差的收缩阈值**。这是否定“用该论文便足以立项”的证据链，不是禁止未来概率预测研究；合法source-only重写或受约束函数prior仍可成为另一个待论证问题，但本次没有新的必要性证据或创新结果。

公式/所列源码路径的置信度高；理论到完整官方运行身份的对应、真正四前缀长外推及本电池数据收益置信度低/未验证。没有把未知因果或健康语义设为否决预测的前提。

## 获取及审计边界

私有阅读缓存为 `.cache/autonomous_research_20261020/literature/function_posterior_qualification_20261021/`，含ACQUISITION/FIVE_CORE_MANIFEST、论文及两张阅读页图；公开报告不包含任何电池数据。首次本地PDF8MiB自定上限在读取body前拒绝，HEAD确认10,187,783B后以12MiB上限读取正式论文；ZIP一次urllib GET在TLS握手失败，随后一次HTTP/1.1读取成功，TLS校验保持。无自动科研重跑、未安装作者依赖、未导入作者模块。候选2、精读1、官方代码文件5；权重/数据集/训练/模型forward/optimizer/Git写入全部0。
