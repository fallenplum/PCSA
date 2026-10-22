# 辅助信息负迁移：有限方法资格审查

2026-10-23。先检索本仓库已读报告，未将ICRM/GREAT/NCF、NSL-PFN或旧参考adapter作为新发现。仅筛下面三个正式对象；其中一个核方法全文核心与固定官方源码，另外两个只作官方摘要级排除。本轮没有读取真实数组、标签、权重或outer，没有运行作者代码、拟合、生成训练清单或修改旧锁/STOP。只新增本报告。

**决定：保留一个可证伪的问题资格——联合训练是否损伤原本强的H预测通路，还是辅助信息到输出的跨域关系本身不可靠？当前没有证据把这两者分开，也没有据此晋级一个新网络。CMRF值得作为机制对照来源，不能直接移植整套算法，更不能把普通冻结/蒸馏/安全融合重新命名为创新。**

## 1. 有界筛选：三个对象，没有第四项扩搜

|正式对象与官方入口|本次实际读取|对当前问题的定位|
|---|---|---|
|[MMPareto，ICML2024](https://proceedings.mlr.press/v235/wei24d.html)；[作者官方代码](https://github.com/GeWu-Lab/MMPareto_ICML2024)|正式摘要、官方README；未精读其正文/核心训练实现，未固定该仓库commit|处理联合任务与单模态辅助目标的梯度冲突。其主任务仍是multimodal，不能把“innocent assistance”读成任意未见域上不劣于强H。当前拼接MLP只有一个轨迹损失，不能仅凭错误增大就声称已存在它定义的双目标梯度冲突。|
|[Understanding Unimodal Bias in Multimodal Deep Linear Networks，ICML2024](https://proceedings.mlr.press/v235/zhang24aa.html)；[作者项目页](https://yedizhang.github.io/unimodal-bias.html)|正式摘要与项目页；未精读证明或核心源码|深线性网络解释融合深度、数据相关性和初始化造成的单模态学习阶段。可提醒训练路径的影响，但不能把其定理直接推广成当前非线性MLP的跨域失效定理；项目页不等于本轮已核可运行代码。|
|[Cross-modal Representation Flattening（CMRF），NeurIPS2024正式会议页](https://papers.nips.cc/paper_files/paper/2024/hash/7b5d3047939b63ed97fcbbee23f8eb77-Abstract-Conference.html)；[正式论文](https://papers.nips.cc/paper_files/paper/2024/file/7b5d3047939b63ed97fcbbee23f8eb77-Paper-Conference.pdf)|23页PDF实际取得；精读正文方法§3、实验选模与限制、附录A实现及B的validation/test关系；未逐页审完所有清单/参考文献。另实读下面3个核心代码文件|三者中最贴近“同域融合可用、整域转移失败”的问题，进一步核其训练/推理边界。没有照搬作者性能数字作为本任务证据。|

## 2. CMRF：究竟迁移什么，不能迁移什么

原文在同一实例的多个模态间建立共同表示空间。简写其核心：

\[
z_k=P_k(g_k(x_k)),\qquad
\widehat z_{k,l}=\delta\widehat z_k+(1-\delta)\widehat z_l,
\quad\delta\sim\mathrm{Beta}(\alpha,\alpha).
\]

带帽表示来自联合student的移动平均teacher；靠近模态k的混合表示作为其蒸馏目标。训练结合融合分类、各模态分类、表示蒸馏和有监督对比。论文Eq11还以源内验证准确率估计模态泛化差异。**这不是保护已有H权重的冻结teacher，也没有未知目标域风险不劣于单模态的保证。** 以上对应[正文Eq5–12及限制](https://papers.nips.cc/paper_files/paper/2024/file/7b5d3047939b63ed97fcbbee23f8eb77-Paper-Conference.pdf)。

固定版本的实际训练图进一步限定了可复用对象：

- [`train_video_flow_audio_EPIC_ours2.py`](https://github.com/fanyunfeng-bit/Cross-modal-Representation-Flattening-for-MMDG/blob/39d97f227f1e4ca41f3ea40870c1fac2d205a443/EPIC-rgb-flow-audio/train_video_flow_audio_EPIC_ours2.py)：`mix_feature`对同一实例的两模态采样混合；训练中teacher前向`no_grad`、蒸馏目标`detach`，student接受梯度。投影为两隐藏层MLP，类默认hidden2048、输出128，主入口另以args传参；最终融合仍是模态特征拼接MLP。训练只更新各模态后端/分类和投影等选中参数，早端预训练特征在`no_grad`中取得。
- [`losses.py`](https://github.com/fanyunfeng-bit/Cross-modal-Representation-Flattening-for-MMDG/blob/39d97f227f1e4ca41f3ea40870c1fac2d205a443/EPIC-rgb-flow-audio/losses.py)：SupCon的正例由`labels == labels.T`定义；传入`None`虽可走同实例多视图分支，但那是另一目标，不能称已经复现原有监督方法。
- [`dataloader_video_flow_audio_EPIC_SimMMDG.py`](https://github.com/fanyunfeng-bit/Cross-modal-Representation-Flattening-for-MMDG/blob/39d97f227f1e4ca41f3ea40870c1fac2d205a443/EPIC-rgb-flow-audio/dataloader_video_flow_audio_EPIC_SimMMDG.py)：同一已划定片段配对RGB、flow和audio；返回模态与类别，不把域ID送入预测器。它是完整片段分类，不是从片段前缀预测未来轨迹。

**不能声称论文与所读示例逐式一致。** 主脚本175–183行的蒸馏是归一化表示的未平方L2均值，audio权重固定为0.5；原文Eq9写平方L2、Eq11给验证表现驱动的权重。示例同时记录student、SMA和平均logits，1268–1278行的`BestAcc`由student验证准确率选择；本轮没有认证论文表格对应哪一份日志/选中工件。原代码每epoch也计算目标test指标；仅train分支优化、验证指标选模，不能因此直接指控标签泄漏，但不能把该执行顺序复制进我们的预测屏障协议。

## 3. 训练与部署的信息边界

|项目|已核边界|电池迁移的差别|
|---|---|---|
|训练监督|源分类标签用于各模态头和同类正例；源验证标签用于选模，论文还用于权重估计|可合法使用source未来轨迹作监督，但连续带mask轨迹没有现成“同类别”正例。新造容量/寿命分箱会改变目标与信息合同，不能省略为实现细节。|
|部署|预测计算只需完整的输入模态与训练所得参数；`validate_one_step`的labels用于损失/准确率，不进入预测特征|不需要目标未来标签反馈、未来动作、参数真值或测试域身份。电池的prefix-only条件预测因此并不被该边界否定。|
|配对/共同语义|同一事件的视听/flow、共同分类目标和预训练语义表征|H是目标历史，M是观测支持，R是早期VIQ参考；它们不是已认证同一潜健康状态的独立视图。R可能主要提供协议/量纲信息，强制对齐可能丢掉有效异质性或放大来源指纹。|
|教师/保护|SMA跟随联合student；没有保留一份固定的强单模态风险上界|即使H表征受辅助梯度损伤，SMA也可能把损伤平均进去。“有teacher/flatness”不能代替保留强H的实证对照。|
|条件泛化|作者在特定分类域上检验经验泛化，源内模态强弱用作估计|源内准确率排序不保证未见电池域同样可靠；没有分布假设就不能承诺任意未见域不负迁移。也不需要先识别电化学因果才允许研究提供容量的预测风险。|

## 4. 与已做PCSA工作的实质差异

本节复用[既有六文件实现审查](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)及旧报告，不重新打开旧数据或模型。旧主张与STOP保持原状。

|旧路线|已经覆盖，不能改名重用|尚未据此识别的对象|
|---|---|---|
|N5/N6|未来SOH几何/因子监督、首未来水平/寿命/形状解码、direct融合；辅助收益受初始化路径影响|不是跨模态表示邻域蒸馏；旧结果没有独立识别联合训练对强H通路的损伤。|
|SAED0/3/4族|自身参考、全局/局部融合、latent/rate rollout、horizon与baseline-preserving结构|CMRF不做未来latent rollout；但“保留baseline、分shared/specific”本身也不新。不能借新训练方法逆转SAED阶段门槛。|
|N43|强SOH-only与RAW摘要、已有条件阳性/阴性探针|信息预算比较并未定位表示竞争或梯度来源；强H仍是不可省略的参照。|
|N45|冻结现有预测器上的检索残差/固定混合；其报告明确未加PCGrad/CAGrad或冻结teacher，Adapter阶段未训|不能说旧STOP已否定所有梯度保护；也不能把新CMRF写成旧检索已验证的延伸。|
|N46|prefix辅助监督、低秩GLS响应外推、同辅助控制；future head不反传base，prefix辅助仍影响base|已覆盖“再加辅助任务/响应适配”。CMRF的不同点是训练中同实例跨输入表示邻域与教师蒸馏，而非从已观察误差外推未来；必要性仍未证实。|
|C0与冻结读出|仓库存在多条C0命名；N1-C0是direct-history对照，N4R有冻结core的global adapter，后续冻结A参考读出已有同容量池化/attention控制|不把不同C0合并成一次实验。固定主干、残差读出、零初始化或gate均已有先例。冻结参考报告明确缺少同构freeze/unfreeze对照，不能归因“冻结成功”，但已证明冻结内部参数不保证最终预测更好。|

入口：[N0/C0结构审查](../N0_ARCHITECTURE_FORENSICS.md)、[N4R冻结adapter](../N4R_FROZEN_ADAPTER_REPORT.md)、[N45报告§计数](../n45/N45_RETRIEVAL_REPORT.md)、[冻结参考解释](../n36_frozen_reference_readout/INTERPRETATION_AND_LIMITS.md)。这是有限报告覆盖，不是“全仓库从未研究梯度冲突”的证明。

## 5. 唯一保留的问题资格及否证条件

**具体问题：HM/HMR的负迁移，是否包含可独立观察的强H通路退化，还是主要出在辅助读取与未来目标的关系跨域改变？** 两者要求不同，不能直接选一个高级模块替代判断。可用两个操作性量说明未来需要区分什么：

\[
d_e=R_e(f_H^{joint})-R_e(f_H^{alone}),\qquad
s_e=R_e(f_{H,R})-R_e(f_H^{joint}).
\]

这里的`joint` H-only读出必须是训练中明确只消费H的合法通路；**不能把已训练融合网络的M/R事后清零当作它**。上述符号仅定义待识别问题，没有计算新风险或新增gate，也不是因果可加归因。

- 若没有H通路退化，而失败集中于辅助到输出关系，则“CMRF缓解被损伤的H表征”这一立项理由被削弱；不能继续靠投影、蒸馏或平坦化解释所有错误。
- 若存在H通路退化，仍需排除同容量/额外单模态监督、SMA平均和普通正则化等解释。只有不牺牲强H、同时取得稳定未见域增量，才支持后续具体结构资格；“比坏HM好”不够。
- 现有416拟合未包含上述明确读出，因此**本报告不声称已定位损伤，不列训练矩阵，不启动CMRF/MMPareto或新safe adapter**。这是区别于“R是否有均值增量”的问题资格，不是已有新颖网络。

优势是将可复核的训练期通路效应与测试期关系迁移分开，避免无限更换backbone。风险是额外读出/监督本身会改变训练，表示对齐又可能抹去R的合法上下文信息；任何后继实验均须独立立项和匹配，不能救本轮STOP。方法身份/所读代码边界置信度高；对当前电池错误的原因及有效迁移置信度低，因缺对应机制证据，不给无依据成功概率。

## 6. 固定身份、读取范围与访问限制

CMRF作者官方仓库由正式论文脚注链接确认；本次经官方API固定commit **`39d97f227f1e4ca41f3ea40870c1fac2d205a443`**（2024-09-13T12:04:04Z），tree `c895c428b396dcb0339d1b3a96a0cf66843ca420`。这只是当前公开代码身份，不等于论文正式实验工件已复现。

|实际取得资源|字节|SHA256|
|---|---:|---|
|NeurIPS正式PDF|446273|`38f9ec4f9dbb40824ca199aae81d99530c077c68727ad94b763cb658db7f4f21`|
|上述固定commit主训练脚本|76399|`62bbe360fc06ef4ddc0f4ee5d538d05597ba39900253c98ffc288f6d2e02b80f`|
|`EPIC-rgb-flow-audio/losses.py`|3650|`e2fd77e47e20115121fd024589e7a3ff26bb8b018d6c7a4e1eea8a71edeac8c2`|
|`EPIC-rgb-flow-audio/dataloader_video_flow_audio_EPIC_SimMMDG.py`|6384|`88ffbb811f008d7b5d0d2402d64e1157646b4884221b002a3f4b7fbf1ed1e78f`|

主脚本实际核对混合、train/validate、损失连接、投影/参数组、SMA和源验证选模片段；另两文件完整读。没有审MMAction底层、HAC变体、所有配置、作者原始split/data/权重或结果工件；没有执行导入/训练/推理。默认branch网页缓存与固定commit显示的行数不同，以上实现判断以固定commit字节为准。网页API/commit缓存数次不可达，沙盒urllib一次WinError10013；随后受审的只读官方HTTP请求成功，全部仅在内存校验，不写源码缓存、不替换来源或下载模型。仅此三份核心源码及一篇方法精读，另两候选仍是摘要级。
