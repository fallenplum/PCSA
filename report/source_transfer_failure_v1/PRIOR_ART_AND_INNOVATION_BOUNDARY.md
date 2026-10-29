# 来源迁移失效：先例、信息预算与创新进入边界

日期及检索截断：2026-10-29。基点：2aa20b4a10af6811e56bc36b5b38973b4372d189。本文只做既有证据与方法先例对齐；不据旧 test 选择新结构，不把本轮尚未交付的 P0/P1 写成完成。外部论文不是本轮同合同训练结果。

## 核心问题与可识别范围

本轮研究对象是固定 K100 SOH/VIQ、mask、自身 SOH100 锚点和 V1.1 支持下的**可用预测增量为何随来源变化**，不是给已有 Mamba 模块换名。需区分：

1. RAW 相对 SOH/common 是否有增量：比较同预算 Ridge-S-A 与 Ridge-RAW-A。
2. Flow 相对 Direct 的函数偏置是否有增量：固定 encoder、输入与监督比较预测头。
3. 该增量是否需要 Mamba：比较 GRU/Flow、Ridge/KRR 和明确的状态接口对照。

这些是不同问题，不能用“RAW+Flow”的一个总分合并归因。预算 A 不输入计划字段；预算 B 的 ISU M2/MATR M3 也只代表既有可核实计划，不代表未来实际温度、DoD、累计 Ah、化学体系或全部控制。未来 provided-record 坐标不等于已核实的物理循环，也不能按真实寿命缩放。

从第一性原理看，未来轨迹同时依赖前缀、未来操作及未观测因素。只给前缀时仍可学习条件预测，但网络更复杂不会自动增加观测信息，也不保证反演出唯一物理状态。反过来，缺少显式工况并不证明前缀完全无预测价值；条件稳定时 RAW 可以间接携带相关信息。二者须由匹配证据区分。

## 既有计算证据应如何并置

| 对照类 | 已核实的函数/信息作用 | 既有结果及边界 |
| --- | --- | --- |
| Ridge-S-A / Ridge-RAW-A | S520 保留 SOH 数值/mask、RAW coverage、汇总支持率；F360 为四段×双相×VIQ×15存储区间摘要。S 不是严格 SOH-only | V1 A：ISU S=0.03481081、RAW=0.02135606；MATR S=0.01052895、RAW=0.01323100。来源各自内部留出，不能跨来源按数值直接排名 |
| Ridge/KRR +M | 同固定特征上的线性与线性+RBF函数空间；source-train 几何及逐 query 支持下求解 | regularized 报告的 ISU RAW收益37.26%、MATR RAW代价34.32%是 +M 合同，不冒充 A。KRR在ISU未胜线性，MATR均值小收益但MG异向，不能概括所有非线性无效 |
| pooled Mamba / GRU × Direct / Flow | 同一编码器内匹配预测头；Flow传播新的64维池化 latent，并非直接使用全部真实 SSD state | ISU GRU-Flow-A=0.01907367、Mamba-Flow-A=0.01959056；GRU也获头收益。MATR Mamba-Flow-A=0.02565123，未超两强Ridge，不能称通用跨来源收益 |
| V2 Carry / Bypass | 观测递推均保留，只改变显式真实 S100 到未来接口 | 固定 C100 时最多128项状态投影；未建立稳定独立收益。V2 MATR新训练0，未获源验证准入，不是该臂MATR阴性 |
| QSR FULL / PROJECTED / BYPASS | matched 训练检验查询 C 访问原 C100 正交状态的预测价值 | FULL=0.02110237、PROJECTED=0.02102779；G/seed反向，强GRU仍更低风险。QSR B/MATR未运行，不能推广成任意动态C或所有SSM的否定 |
| FULL_CFIX | 关闭已训 FULL 的查询读出项，零新增训练 | 干预变差只表明该冻结网络依赖动态读出；同时改变 P、Sinf 与真实 state 的读取，不证明额外正交 S100 必要，也不替代重训对照 |

来源见 [V1最终决定](../battery_mamba_prefix_future_v1/FINAL_RESEARCH_DECISION.md)、[核/线性来源差异](../regularized_nonlinear_matr_v1/FINAL_RESEARCH_DECISION.md)、[V2最终综合](../mamba_flow_v2/FINAL_MECHANISM_SYNTHESIS.md)、[QSR最终决定](../mamba_query_observability_20261029/FINAL_RESEARCH_DECISION.md)。这些是历史开发证据，非本轮新拟合或盲测。

原 Ridge 实现对每 query 的实际支持中心化求解，source 无监督时保留零残差、单样本时只用截距，再加本电池锚点；scaler/恒零列处理及九 alpha 选择均须按本轮实际子训练集认证。固定核几何和带宽只来自 train。P1 不能沿用全 ISU scaler 冒充 ~39块训练量对照。

## 原论文与作者代码：哪些思想已经存在

以下是定向核查，不是穷尽文献搜索。固定代码、原文位置、Git blob与本地证据哈希见 [来源清单](../../results/source_transfer_failure_v1/PRIOR_ART_SOURCES.json)。

| 方法先例 | 已核实机制与合法使用范围 | 与当前合同的区别 |
| --- | --- | --- |
| GRU encoder–decoder；Latent ODE | 观测压缩、门控记忆、隐初态到任意时间预测已有先例；[GRU原论文](https://arxiv.org/abs/1406.1078)、[Latent ODE](https://arxiv.org/html/1907.03907v1) | 将encoder换为Mamba或把预测头写成连续流，不自动形成新预测范式；当前固定仿射流比通用Neural ODE更窄 |
| Ridge / KernelRidge | L2正则回归与核函数扩展是标准方法；见 [官方说明](https://scikit-learn.org/stable/modules/kernel_ridge.html) | 本地 masked-query、锚定与分组选择是任务适配；线性+RBF、指数状态特征或新核名本身不是电池机制创新 |
| Li等，Applied Energy 2025，125703 | 早期特征预测三项经验衰退参数，再生成完整容量函数；[作者固定 notebook](https://github.com/tingkai-li/empirical_early_prediction/blob/6709a7ca155b1e1c91aac9e36edb7b6c733d09f5/Main_study/end_to_end.ipynb) | 经验函数含幂项与sigmoid项，主研究坐标为Ah-throughput；代码在各test真实N_true坐标评价。该坐标合同不等于已知未来record index，不能直接混分数，也不能自动判为推理泄漏 |
| BatteryMFormer，KDD 2026 | 双视图、条件查询/attention、跨电池轨迹记忆均已有；[原论文](https://arxiv.org/html/2605.27044v1)、[固定官方模型](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py) | S≤100整轨迹任务更接近，但使用SOC、cycle descriptors及aging-condition。原文条件tuple含材料/厂商/形成协议/温度等，A不具备，B也只M2/M3；移除这些信息属于适配实现，不能宣称原模型同合同已训练 |
| PhyMamba，2026-08-28预印本 | 两阶段aging特征，Δ加α|u|并影响写入/读出；见 [原文§III、Algorithm1、§IV-A](https://arxiv.org/html/2608.27978v1) | 当前c结束的滚动100记录、固定H，论文正式评分为c+H单个末端点；不是BoL100→dense全程group-macro。可认证作者代码与会议接收UNKNOWN |
| Mamba2 / SSD | 输入依赖Δ/B/C与真实state cache是原生结构；[ICML2024论文](https://proceedings.mlr.press/v235/dao24a.html)、[官方实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) | 动态C、门控、局部混合不是本轮原创；dense PyTorch SSD实现仍O(L²)，不借官方fused内核宣称效率 |
| RC-Mamba，2026-09-23 | HMM后验条件化Δ/B/C，末后验Markov传播可支持未来条件；见 [原文§3.2.4、§3.3.4](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1903497/full) | 金融概率多步任务，另含已知日历/身份；不证明电池有效，但直接排除“未来条件化C本身首次提出”的叙事，认证作者代码UNKNOWN |
| 多尺度/双流电池Mamba | 既有矩阵已有小波/跨尺度、局部-跨cycle混合等近邻，见 [模块审计](../mamba_prior_art/MODULE_LEVEL_AUDIT.md) | 部分仅出版社摘要/未获源码，UNKNOWN不能编实现；简单叠多尺度/图/记忆不自动解决本轮来源差异 |

BatteryMFormer 固定 forward 在生成预测后，才在 training 分支消费未来轨迹作辅助监督；监督使用未来标签不等于部署偷看未来。需要另查数据构造、条件embedding与推理调用。本次重新用 GitHub 连接器核对固定版本 forward，未运行作者训练。Li2025固定notebook也重新核对经验函数与N_true调用，未下载/运行其数据。

## 五条竞争解释：当前能说什么

| 假设 | 已有支持线索 | 反例与替代解释 | 本轮 P0/P1 可提供的判别证据 |
| --- | --- | --- | --- |
| H_condition：RAW主要反映群体条件 | 旧ISU固定共同支持分解中，RAW主要降低共同轨迹误差，中心化项变化较小；快照/均值也保留较多收益 | 控制两项倍率不等于控制DoD/温度等全部条件；共同误差也含目标处理与测量因素；不能直接叫“学会识别协议” | 只在组内有足够重复电池/共同坐标时分别列组均与中心化误差，报告严格支持；不足则NOT_ESTIMABLE |
| H_horizon：监督/函数跨度失配 | ISU/MATR可见时距、每query支持、寿命分布不同，普通Flow在MATR远端有代价 | 旧MATR原test评分点全部在train dense/最近受训query覆盖内，72个尾部无监督query不是已证原因；范围覆盖也不等于支持充足 | 分开dense支持、128实际监督、最近query、相同101–200/201–500/501–800/1000坐标与原full分母 |
| H_sample：电池数/组数/有效监督量 | MATR每MG train39，ISU约99/102；固定F360/S520及复杂encoder均可能组合敏感 | 数据量与来源不是独立随机因素；少样本不能单独解释为何何种特征有用 | 预登记4个seed、完整训练组、~39块、子train独立scaler、固定九alpha与原val；全子集结果都保留 |
| H_protocol：未知未来控制造成不唯一 | A没有未来实际控制，B只提供有限计划；同前缀可对应不同未观测条件 | 固定实验计划可能使条件预测仍可行，不能因未提供化学标签就断言无法预测 | 审明计划字段是设计值还是后验测量、来源内留组含义与未知因素；不能只按dataset名称猜化学因果 |
| H_observability：未来接口不够 | 固定C数学上只有128项状态投影；QSR开放更多读向量但未满足晋级 | 工程可达/梯度非零不等于独立预测增量；该负结果不证明所有SSM无信息；优化/表示共同适配仍未排除 | 原QSR负结果保留，不重加U/rank/谱；只有新的源验证误差定位可讨论新机制，不能从状态维数大直接推模块 |

五条解释可同时成立，P1不是随机跨来源因果实验。即使~39块ISU中RAW增量消失，也同时改变协议组合、每query支持与重拟合标准化几何，只能提高样本量解释的相容性；若仍稳定，也不能唯一锁定测量/协议原因。若子集差异很大，首先是样本/组合敏感性证据。

共同误差分解只在同组、同坐标、同一电池集合和一致权重下有平方误差恒等式。令e_i=ŷ_i−y_i，ē为组均，则 mean(e_i²)=ē²+mean[(e_i−ē)²]。**MAE没有该可加恒等分解**；不得把不同支持或组均MAE相减称为纯个体贡献，中心化项也不等于纯个体老化方差。

## 什么样的问题才足以支持下一次网络研究

一个可发表问题应指出：哪种可观测前缀信息在什么条件下失效、现有强函数类为何未充分解决，以及新机制怎样改变该具体依赖。它不能只宣称“状态更大”“核更灵活”“曲线更物理”“C更动态”或“多尺度更先进”。

只有本轮**源训练/验证**在明确分母上形成可重复未解误差，且不能由普通函数头、GRU/Ridge、样本/组组成和已知输入差异合理解释时，才考虑至多一个层替换假设。下一次登记必须同时写出替换层、数学更新、同信息匹配控制、失败条件及真正未暴露的来源/协议；不能从本轮旧test的最好窗口反推设计。

若主要证据是小样本/协议组合敏感、观测不足、支持不可估或几条解释仍难区分，正确出口是 **NO_JUSTIFIED_ARCHITECTURE_NEXT**。这不是宣布研究没有价值，而是不给“再叠一个Mamba模块”授权；应先补齐独立条件覆盖、重复测量与未暴露验证。本文文献本身不授权新网络、神经训练、核候选或数据下载。

真正未暴露验证须明确未参与历史选模/设计、source-only统计、物理电池及协议身份、未来计划可用性、相同评分支持与强参考。新命名split或跨MG角色互换不抹去历史开发暴露，来源内重新训练也不是零样本跨来源迁移。

## 出处可靠性与限制

本次正常访问Google搜索URL返回工具不可访问，未读取其结果页，也未绕过验证。已直接核对arXiv、proceedings、出版社/官方文档和GitHub作者仓库；复用既有有范围文献审计，不重做大范围搜索，不声称穷尽。UNKNOWN表示此次未认证，不是不存在。

旧MATR_P3/MAIN_REPORT有模板残留“选中预算=None”“没有可核验记录”，而同页执行回执与上级最终报告为A预算8单元已完成。旧文件不修改；执行身份以冻结锁、选择seal及receipt为准，不能把模板残留当作缺训练事实。完整本轮来源认证与人口/scaler/checkpoint清单由独立来源表交付，本文代码/报告哈希不替代权重复算。

优势是正负先例、输入与评分合同、函数偏置和状态接口被分开；风险是作者实现核查不等于全论文复现，来源因素共变、有限组和反复开发暴露仍限制归因。固定源码/原文依赖的置信度为**高**；唯一失效原因、物理隐状态和新方法创新性为**未建立**。在本轮P0/P1证据审定前，不宣称已达到CCF B/A标准。
