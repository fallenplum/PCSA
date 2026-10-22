# 早期VIQ＋容量历史：新增近邻文献有界核查

2026-10-23。独立于正在执行的source预测检验：没有读取本项目真实数组、标签、权重或held预测，没有运行模型、训练、测试或Git，不改变任何既有gate。只新增本文。

**本轮未取得足以直接支持“无独立T/体系/未来操作输入、固定早期前缀到跨来源完整容量轨迹”的新增强方法证据。** 核到三篇正式Nature Communications研究，可澄清当前估计、在线控制、物理状态监督与长程外推的差别；不据此新增训练矩阵或组合高级模块。这是有界检索结论，不是声称全领域不存在相关论文。

## 检索与阅读范围

先对当前checkout既有文献表及评议有界rg，排除已读ICRM/GREAT/NCF、DCL、DreamerV3/TD-MPC2、Joule化成、BatLiNet、BatteryGPT、iMOE、Tao及PBT等。使用当前可用web检索，搜索2024—2026 Nature Energy/Joule/NatComm和正式ICLR/ICML/NeurIPS入口；检索命中但未取得足够原文的其它对象不列候选，也不把Scientific Reports、综述或工作坊冒充指定顶会/顶刊。没有完成全领域系统综述。

本轮只进一步核查以下三个新增对象。部分原文访问受限，表内明确区分实际全文与检索可见正文，不能将后者称为全文精读。

|正式对象|实际读取|官方实现状态|
|---|---|---|
|Wang等，*Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis*，Nat Commun 15:4332，2024-05-21，DOI10.1038/s41467-024-48779-z|出版商/PMC直接全文遇IDP或浏览器挑战；核出版商可检索摘要、迁移方法段及PubMed图6说明，**未全文精读或核SI**|实际静态读作者README、`Model/Model.py`、`dataloader/dataloader.py`及`main_adaptation - fine-tuning.py`；访问日main，不称固定论文运行版本|
|Wang等，*Real-time artificial intelligence for solid-state lithium metal batteries*，Nat Commun 16:11160，2025-12-16，DOI10.1038/s41467-025-66079-y|实际读取官方HTML主文、Methods状态感知/智能循环/材料和代码可用性段；未精读SI|核作者README及`Env_SingleBat.py`；未运行设备接口、仿真或模型，不称论文复现|
|Yu等，*Battery smart sensing via a virtual reference electrode*，Nat Commun 17:8336，2026-08-11，DOI10.1038/s41467-026-76535-y|直接HTML/PMC全文受IDP/浏览器挑战限制；核出版商检索可见Results、部分Methods、Discussion及可用性段，**未逐页全文/SI精读**|核论文指定Zenodo代码元数据与链接到的作者仓库README；tag页面未成功，未核核心训练实现，不下载ZIP、数据或权重|

## 1. PINN4SOH：带学习动力学约束的当前SOH估计

正式摘要界定为由充电结束前短片段统计特征估计SOH。主文可见迁移段提出冻结动力学、微调特征到SOH映射；它不是本项目的零目标域标签设定。[正式入口](https://www.nature.com/articles/s41467-024-48779-z)、[PubMed及图6说明](https://pubmed.ncbi.nlm.nih.gov/38773131/)

官方代码更明确：`solution_u(xt)`接收17维特征/记录坐标并输出当前u；训练使用相邻记录的`x1/x2/y1/y2`。动力学残差为`u_t − F(xt,u,u_x,u_t)`，是学习的约束，不能直接当已指定的LLI/SEI方程。适配分支使用目标电池标签损失，仅冻结`dynamical_F`。其loader对传入整张CSV先作异常值处理和逐电池统计变换，不能原样迁为严格前100、source-only scaler流程。[模型](https://raw.githubusercontent.com/wang-fujin/PINN4SOH/main/Model/Model.py)、[loader](https://raw.githubusercontent.com/wang-fujin/PINN4SOH/main/dataloader/dataloader.py)、[适配](https://raw.githubusercontent.com/wang-fujin/PINN4SOH/main/main_adaptation%20-%20fine-tuning.py)

**对本项目的推断：**测试时逐记录输入该记录观测特征，不能把一条完整SOH估计曲线等同于仅前100记录后的开放环预测。若用它预测未来u，还需未来特征或另行预测特征，这一缺口未由该代码自动解决。可借的是“观测映射与动态约束职责应分开检验”，不是立即加PINN loss。它与PCSA观察器的显式innovation更新不同，但学习动力学、辅助一致性已有覆盖；不能把类似串联称首次提出。当前直接函数控制仍不可省。

## 2. 实时固态AI：诊断状态可用于闭环动作，不等于固定前缀外推

主文用连续三圈V/I曲线图像、ResNet50分类稳定/转变/衰减状态，再由DQN选择下一组三圈的电流/截止策略；状态标注依据容量曲线导数。28块感知电池按电池划分，后续闭环实验电池另留；体系集中在NMC811/锂金属固态结构，实验有受控环境。容量曲线改善是实际干预后的测量结果，不是提前输出的完整退化预测曲线。[主文及Methods](https://www.nature.com/articles/s41467-025-66079-y)

官方`Env_SingleBat.step`将action变成电流/截止设置，调用`pycontrol_single(..., Virtual=False)`取得新V/I/时间，再生成观测和reward；README明确完整运行需真实测试硬件。[官方环境源码](https://raw.githubusercontent.com/wmy1994/Real-time-AI-for-solid-state-batteries/main/Env_SingleBat.py)、[README](https://github.com/wmy1994/Real-time-AI-for-solid-state-batteries)

**对本项目的推断：**这里的未知未来动作由控制器逐步选择，未来每三圈还有新观测。我们在第100记录后没有观测更新或动作控制，两者信息结构不同，不能把DQN的寿命延长数字作为离线预测精度依据。可迁移的问题是容量相近时，曲线是否保留与随后转变风险相关的特征；本轮没有给它建立标签或训练资格。形状编码也早于本工作和PCSA已有实践，不能据新发表年份把图像化/状态分类包装成新机制。

## 3. 虚拟参考电极：独立物理监督与仅预测latent有何不同

出版商可见正文明确用三电极实测负极电势NEP训练模型，再在二电极可测信号上在线估计NEP；模型体系为LFP/石墨，实验25°C，候选特征池含V/I/Q及短时滞后等，最终筛选五项的完整定义本轮未核。其后根据实时预测的NEP调电流，另以显微表征核相关析锂边界。它估计贯穿寿命的当下内部量，没有证明只用早期前缀预测其余寿命容量轨迹。[正式入口与可检索正文](https://www.nature.com/articles/s41467-026-76535-y)

论文指定[代码Zenodo V1.0.0](https://zenodo.org/records/21077954)；实际核到软件元数据及[官方仓库README](https://github.com/FredYu716/Supplementary-open-source-code-for-manuscript)，分为ML性能与Arbin控制部分，后者需设备CTI接口。没有读取核心训练源码，不自行补编网络层数、因果特征或完整归一化链。

**对本项目的推断：**它提供了可写“预测物理状态”的一种强证据路径：独立测量监督及对应实验参照。我们没有NEP标签，不能让latent取同名后借其物理解释。另一方面，预测目的不要求先增加三电极测量，现有条件预测探索仍可合法继续；只能把输出称预测隐表征。可借的是把独立物理监督、观测可用性和预测用途分开说明，不是追加一条NEP虚拟分支。

## 证据与候选资格分开

|判断|本轮结论|
|---|---|
|新增正式发表与官方来源是否核到|是；两篇存在明确全文访问限制，均已披露|
|是否新增了等信息、跨来源、固定早期前缀到完整未来容量轨迹的可直接采用解法|没有获得这样的新证据；不将在线估计/控制误写为离线完整外推|
|是否证实当前RAW/参考无信息|没有；不同目标和信息预算不能作这种否定|
|是否可修改当前训练、gate或在局部结果后换模块|不可以；本次文献工作独立于在途执行与评分|
|是否登记新高级网络或矩阵|否；当前材料不足以支持直接PINN、DQN或虚拟物理状态组合立项|

**优势：**把“当前估计”“在线新观测＋控制”“有独立内部量监督”与“固定前缀长程预测”分清，可避免用不等信息成绩讲故事。**风险：**检索范围有限、两篇全文与实现覆盖不完整，不能声称排除所有近邻或完成新颖性查新。

对官方发表身份、已核实现接口和任务不等价判断置信度高；对这些方法经重新设计后的本任务效果无验证。下一步若进一步阅读，应由本轮完整预测结果暴露的具体局限决定原文对象；不因目前缺少新解法就扩大adapter或改科学门槛。本次到此停止。

## 随后补核：固定官方源码身份

root在同日以官方公开仓库的`ls-remote`核main，并按完整commit只读获取四份源码。没有执行或导入外部源码，没有读取本项目数据或增加训练；TLS验证保持启用。前述两篇正文访问限制仍在，固定代码阅读不能代替全文/SI。公开仅保留链接及哈希，外部源码原字节与读取manifest保存在本地私有目录。

|固定版本与核读文件|SHA256|
|---|---|
|[PINN4SOH cc3cc505 / Model/Model.py](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/Model/Model.py)|`b146b179a7267a50bed231a99ad5b161b14f8c527b62c376bf286aa7995e0fca`|
|[同版本 dataloader/dataloader.py](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/dataloader/dataloader.py)|`192169eed4e172934d39ba4773074abd37f147170c1996327d6fd0ad2a8790fc`|
|[同版本 main_adaptation - fine-tuning.py](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/main_adaptation%20-%20fine-tuning.py)|`7bff63b74489a2f6954d41461ee2e51c23cf4e24672cdccb8fae959f32e05b8b`|
|[实时AI 2028412f / Env_SingleBat.py](https://github.com/wmy1994/Real-time-AI-for-solid-state-batteries/blob/2028412f096a7c6edc280b14224ae2b6d28bc03b/Env_SingleBat.py)|`9b359f437124642184a8e12401f14b8d9efa2fc2ae04be952d89487cc3804a63`|

PINN固定模型核读范围为MLP/Solution_u、forward及训练/预测路径。其观测映射经过17→60→60→32编码和32→32→1读出，含正弦激活与dropout；35维动力学输入拼接观测坐标、u及其一阶导数，残差是u_t减该学习函数。适配文件23–64行使用y1/y2监督并冻结动力学网络；loader42–81行在整张传入CSV上处理统计后组成相邻观测。**这些是所核源码的接口事实，不是证明学习函数代表独立电化学方程；没有未来观测特征时，该预测接口也没有自动给出完整开放环轨迹。**

实时AI固定环境核读step/reset及reward路径：action选电流/截止后，step调用真实测试控制接口取得新V/I/时间，再更新形状观测与reward。root另实际核官方HTML Methods中state perception、intelligent cycling和code availability：28块同构型电池按16/6/6块划分、ResNet50感知和DQN闭环。这里的测试新电池、每三圈新观测、动作空间及实际控制都不能省略后仍称相同实验。可借鉴状态感知与决策职责分离；没有据此设计本项目的actor/critic或增加未来输入。

补核没有改变当前source预测资格、既有停止门槛或前述有界检索结论。
