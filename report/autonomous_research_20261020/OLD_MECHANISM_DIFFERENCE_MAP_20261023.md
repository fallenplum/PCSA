# 旧机制实质差异与执行状态对齐

2026-10-23。只读起点HEAD：`536ab95f61f8b9c8ff6ba36204991f2a12b11f7e`。本次定位已提交源码、锁和既有报告，补核相关forward/损失代码与当前文件SHA；没有运行模型、训练、评分或测试，没有打开数据/预测数组、原始标签文件、checkpoint或outer。下列数字均引用既有报告，没有重新计算误差。仅新增本说明，未执行Git写操作。

**结论：保留原预测路径、零初始化修正、静态参考调制、参考cross-attention读出、前缀辅助监督、共享均值加个体残差、观测减prior更新，都已有具体实现或执行证据，不能换名当作尚未检验的新机制。观测支持M的显式控制与整域留出也已执行；但这不是已实现、已验证的“观测支持去偏”。**

## 八组最相关对象

|对象组与实际状态|实际输入、forward及损失|已经得到的证据和未执行边界|下一轮必须说明的实质差别|
|---|---|---|---|
|**1．N5/N5R/N5P→N6：已执行的几何诊断、因子预测与解码**|N5类先研究未来SOH几何；N5R包括真实寿命/系数参与的oracle重构，N5P再从冻结历史表示探测因子可预测性。N6 `N6FactorizedModel.forward`：历史RAW＋SOH/physical→8维形状、预测寿命、预测首未来水平→SOH轨迹；以零初始化标量作`direct + tanh(gate)*(factorized-direct)`。损失为轨迹MSE加形状、寿命、水平三个因子监督；不生成未来cycle内VIQ。|N5原完整128点协议为`N5_INVALID_PROTOCOL`；不能把后续另立的masked/oracle诊断当原N5通过。N6四开发fold仅2胜2负，`N6_MIXED_OR_INCONCLUSIVE`。辅助学习R1/R0为1.790972%/1.827311%，但另一匹配restart路径S1/S0为1.730160%/1.685114%；方向不一致。三种子与outer确认未由该轮完成。|仅增加“低维物理latent”“形状/水平分解”“零初始化因子分支”会重复已有功能。必须区别预测SOH因子、真正生成未观测VIQ与可识别物理状态；oracle低秩可重构不等于可预测。|
|**2．SAED家族：自参考、潜状态推进、global/local和基线保留均有执行**|SAED0以绝对与自身早期参考差分分支融合；SAED3确有query条件latent rollout、非负率及积分SOH。SAED4R `BaselinePreservingFusionModel.forward`保留原N1 direct计算路径，另加零初始化correction；B1普通容量分支、B2局部曲线分支、B3时距gate。4R主路径参数仍可训练，轨迹masked MSE联合训练；不是冻结旧模型。|SAED0 self胜A0约0.047162pp，却逊于global约0.008985pp；其M2/M3未启动，不能误说整个SAED未做动力学。SAED3实际screen完成且失败；H1编码的单seed收益在等active参数三seed控制后仅0.007068pp、1/3seed正。4R的B2/B0为−0.006895pp，B3/B2仅+0.002570pp、1/3seed正。|“全局/局部”“热力学/动力学”“保留baseline＋局部时距gate”都不能仅凭名称算新。已学latent推进不等于真实电化学动力学；4R的路径保留不等于固定权重，更不保证风险不升。|
|**3．N43：同信息直接函数、参考/OT与条件探针已执行**|`n43_common.inputs/target_arrays/ridge_queries`在K=10/25/50/100使用SOH、VIQ固定区间摘要、早期参考/OT变化与部分已观测工况，直接回归未来SOH残差后加anchor。P4/P7含共同SOH，不是RAW-only；工况仅是已观测历史。Ridge与MLP不是潜状态识别器。|主试验512 fits、条件子集624 fits已完成，不能将重叠结果条目当独立fit。K100 SOH Ridge/MLP约2.8552%/2.9514%；OT曲线组约7.6826%/3.2318%。四个K的OT门槛均失败，但SNL同域曲线存在局部信号反例。|“自身相对曲线可能携带信息”与“能跨域迁移”早已分开；不能只胜弱联合backbone、不比强SOH函数，也不能把局部阳性或整体失败写成RAW普遍有用/无用。|
|**4．N45：已执行固定检索，学习型Adapter未执行**|`Bank.query`按SOH100、早期降幅/斜率及Pearson匹配Top5，value为源future−源anchor，带原mask；目标anchor＋检索残差，再以固定0.25混合M4。RAW不参与key相似度。无神经新损失，源future是训练记忆，不是目标未来输入。|Gate A固定混合比M4平均+0.172983pp、3/4域正，但仅2/4域胜错配value、2/4胜source均值，支持覆盖门亦失败；共同支持检查没有消除特异性失败。`STOP`；Gate B Forecast-Space Adapter未训。|不能将“群体残差库＋本电池匹配/特异修正”说成未尝试，也不能把未训练Adapter的设计当已证实模型。新增方案须区别检索value对应关系、群体均值先验与真正个体增量。|
|**5．N46：共享预测器＋前缀误差适配已执行**|`prefix_summary/forward`分别编码K100、K50、K75；支持标签位于已观察的100记录内。响应为`y_support−support_mean.detach()`；共享网络生成低秩函数basis，GLS/ridge求本电池系数后外推。`adapted=mean.detach()+correction`阻断head主loss回传base；base仍以`future_MSE + .1*prefix_support_MSE`更新，head另用未来MSE。CE/EE槽固定零。|核心32神经＋20神经参考＋16 Ridge task/alpha拟合的单seed内部screen完成；`STOP_PRIMARY`。P_FULL/B0收益0.183912pp，但P_FULL/B1仅0.001952pp，低于0.03pp门槛；P_ISO四域均更好。支持拟合MSE下降不保证未来修正有益。N46确认C与N47未启动。|“共享均值＋个体latent/系数”“用前缀重放误差适配未来”“保护base梯度”已有直接近邻。必须单列辅助学习收益与适配净收益，并提出可证伪的支持→未来迁移假设；不是给GLS/adapter换名字。|
|**6．N36参考联合调制与冻结读出：两种不同保护方式均执行**|联合A/B/C/D保留差分TCN，以45维参考＋8维SOH摘要→rank8系数，对128维delta token加性/乘性调制；回投影零初始化，但原主干联合训练，损失为共同query MSE。后继冻结读出复用8个A checkpoint及缓存历史状态/原预测：R1无参考、R2池化参考、R3两头cross-attention读15个参考token；只训练12,033参数头，`final=A_original+correction`，最后层零初始化。|联合32训练及32次已暴露inner评估完成：D/C/A MAPE为3.296739/3.275912/2.806249%，D没有稳定收益，未识别失败究竟来自信息、域线索或表示扰动。后继24读出训练与24次inner评估完成，A新增训练0；R3/R2/R1为2.772888/2.778065/2.807012%。R3较R2仅+0.005177pp、2/4域正，τ50/100/400反向；阶段按约结束，不推出attention必要或冻结致胜。|参考FiLM/低秩交互、静态条件、冻结主干、按h读参考和同参数普通读出都已比较。二轮不能当“仅冻结”的单因素比较。尤其新增头冻结后仍能使最终预测变差，零初始化也不是风险保证。|
|**7．观测状态observer：具体innovation更新已做P0，而完整共享/个体演化设计未完成**|`ObservationStateAudit.forward`：45维参考→初态；前100条46维差分VIQ＋SOH→prior观测预测→GRU更新。GENERIC吃当前观测，INNOVATION吃观测−prior预测；两臂同45,646参数/初值。loss为未来query MSE＋0.1前缀prior观测MSE，前5参考warmup排除辅助监督。最后/平均posterior接Direct Head＋anchor；**100之后没有latent rollout**。|8次seed42 source训练完成，P0 STOP；条件P1的8次3407未启动。MAPE由1.782737%降至1.748416%，却仅2/4任务正；τ50/100恶化0.026416/0.073073pp，电池改善比例0.503075；prior观测MSE反由0.002570升至0.011432。|“观测残差更新＋重构辅助”不是尚未试过。已提出的参考观测方程、个体演化参数a与100之后共享F开放环，是设计讨论的一体方案，不能把现有P0当其完整实现或效果证据；也不能忽略SAED3已经做过的另一种rollout。|
|**8．当前C信息嵌套与静态参考整域留出：均已完成，均未晋级**|C原生`extract_features`构造H100、M210、R90、D270；M显式观测支持，R先逐point最早五槽winsorized参考再patch，D为有支持差分统计。前轮H/HM/HMR/HMRD直接MLP；后轮H/HM/HMR同400槽图、未开放槽置零，H_STRONG100、H-Ridge；每fold统计只fit非held域。共同loss为128query encoded MSE，MAE选模，无观测重构、正交/对抗或去偏loss。|32 source fits完成：H/HM/HMR/HMRD全程MAE为0.085693/0.074373/0.064143/0.058538，HMRD近端较H/HMR恶化10.2210%/14.2719%，`STOP_DYNAMIC_RAW_ADVANCEMENT`。随后整域留出416拟合/288单元全部完成：H/H_STRONG/HM/HMR/Ridge为0.136177/0.136645/0.287721/0.262656/0.153965；HMR比HM改善8.7116%，仅5/10域正、改善比例47.5950%，近端较HM恶化10.2301%，且逊于强H三组，`STOP_STATIC_REFERENCE_TRANSFER`。|不能再以“增加M”“增加静态R”“重做fold-local/OOD”本身作新模型创新；这些已有执行。M可能是协议/域代理，尚未证明其有害原因，也未执行能分离/去除这些线索的专门机制。给定HM的局部增量，不能代替整个构造超过强H的证据。|

各行来源依次为：[既有六源码边界核查](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)、[N6决定](../N6_DECISION.md)及[辅助对照](../N6_ABLATION_REPORT.md)、[SAED4R决定](../../results/saed4r_baseline_preserving_fusion/SAED4R_DECISION.json)、[N43报告](../n43/N43_MAIN_REPORT.md)、[N45报告](../n45/N45_RETRIEVAL_REPORT.md)、[N46独立决定](../n46/N46_FINDINGS_AND_DECISION.md)、[N36联合调制](../n36_reference_modulation/RESULTS_REPORT.md)及[归因限定](../n36_reference_modulation/ATTRIBUTION_BOUNDARY_ADDENDUM.md)、[冻结读出](../n36_frozen_reference_readout/RESULTS_REPORT.md)、[observer结果](observation_state_audit_v1/RESULTS_REPORT.md)、[C信息结果](c_raw_information_v1/RESULTS_REPORT.md)与[整域留出结果](reference_transfer_v1/RESULTS_REPORT.md)。N5R/P、SAED较早阶段的完整runner不在本次重新全栈审阅范围，沿用已有核查及已存决定，不称独立复现。

## 四个容易混淆的功能边界

|说法|已经实际做过什么|不能偷换成什么|
|---|---|---|
|**保护SOH基线**|N6/SAED4R有原路径＋初始零修正；N46有head→base梯度隔离；N36冻结读出真正固定A权重。|这些旧base多数本来就是RAW＋SOH联合模型，**不是本轮C最强H-only基线**。当前C的H/H_STRONG/Ridge是独立对照臂，HMR不是其受保护残差。没有由此证实“在强H-only之上使用RAW必不劣”的机制。|
|**静态参考条件化**|SAED自参考、N36低秩token调制、冻结pool/attention参考读出、observer的reference-conditioned初态与观测decoder、C直接R摘要都已执行。|不能把换交互层或换名context视为新问题；不能把不同合同下的平均差归因为参考本身或冻结本身。|
|**共享/特异分解**|N6预测个体形状/寿命/水平；SAED有global/local表征；N45有群体future bank；N46有共享均值＋本电池响应系数；observer有共享网络＋本电池参考/状态。|这些是预测参数化，不是已识别的“共性退化规律＋个体物理参数”。本轮范围未找到参考/个体演化参数被独立识别并跨域验证的完成证据，也不能据此宣称全仓库或文献没有此类方法。|
|**观测支持去偏**|C的M210显式控制、保留mask/缺槽、训练域内统计、同图信息遮挡、整域held评价已做。|M是支持描述而非去偏算子；fold-local仅防统计跨角色混入，不自动消除协议指纹。未见本轮登记并完成的专门支持去偏目标及其匹配有效性证据；这仍是未确认项，不是可自动晋级的新机制。|

**命名冲突必须避免：**N36早期机制归因的R1/R2/R3分别指零RAW、绝对RAW、自身差分；此处冻结读出R1/R2/R3分别指无参考读出、池化参考、cross-attention参考。它们不是同一组三臂。

## 可复核的实际代码身份

旧六个核心文件本次现存SHA仍与[既有逐字节版本表](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)相同：N6最后修改commit `90c9d1fe72b234d1ec9aa965c3c4ba49ccaa5eb5`，SAED0 `69b542daecb01ac0db42a3499fcd0cdc37544647`，SAED3 `665c8ef18e91efd9a26709a86b49dfc5f70fe01d`，N43 `a52865ac3ca92a65bf77f9b7b6f508f5e64b4473`，N45 `c0c03a1f9ee4951080e4b5cceb727f361e783256`，N46 `f1b88af1e265cdd304048c89f69c4dbd3fdf77eb`。它们是当前方法身份的来源，不是本次新增训练版本。

|本次补核的文件|SHA256|关键位置|
|---|---|---|
|`src/models/saed4r_baseline_preserving_fusion/model.py`|`5b4a462fe4bd698b26d96e7f5fbb464e6205e70d7a6693cbe5b80f1d1516180b`|35零修正；91–99主路径可训练；130–144加性输出|
|`src/models/n36_reference_modulation/model.py`|`35a2ce215d89922b675e1d3e254ed287a5e2eeb8fa08e2d74d0b433aebe476c6`|35参考/SOH摘要；94–97 rank8；136–158调制|
|`src/models/n36_frozen_reference_readout/model.py`|`0ecbd68cecb0485e5d582ed67ef1670345f7068874a4d2d01e950eb3b467c38d`|83–128三头/零末层；143–177 detach与参考读取|
|`src/models/observation_state_audit/model.py`|`fec42f55c974f12cca2cbb5d27ba87cf8f6b85cef2697040138d6a6d956a4bcb`|65–99 prior/update/Direct Head与辅助mask|
|`src/models/c_raw_information_baselines/model.py`|`224b8508fe0fed23be468bf3953159afdab252556dcfd5362a70c02acf30611c`|18–40宽度与共同head初值；42–59锚定direct|
|`scripts/autonomous_research_20261020/c_raw_information_features.py`|`decd8be452e7ac2d10d47f457329b3971d29bbc1c83ca7f980ce350d502a13e0`|46逐point参考；73信息定义；112起M/R/D拼接|
|`scripts/autonomous_research_20261020/reference_transfer_common.py`|`5bf05322a4005885c31e277e459471cfbb76f2ce76915d2ec2a8403645d9d137`|206–217同图遮挡；331结构/初值核验|

执行锁对应：

- N36联合调制：`configs/N36_REFERENCE_MODULATION_LOCK.json`，SHA `0bdfe3ea74c709c37c9d9596edb7368e843e3df59ddf79354e494374a2cb5642`。
- N36冻结读出：`configs/N36_FROZEN_REFERENCE_READOUT_LOCK.json`，SHA `7b84a54fd8e6bdef3391e806fcdf1eba3ab45ea62ec2452ecd83076beb546467`。
- N46实际E02身份：`configs/N46_E02_EXECUTION_LOCK.json`，SHA `f76e789bc2983d41bda33639aa4a0cbcfa00f6eadb62341148ab4f427e3d8f88`；保留原锁及E02工程说明，不把旧首执行身份抹去。
- observer：`results/autonomous_research_20261020/observation_state_audit_v1/EXECUTION_LOCK.json`，SHA `5b616b53a9a72b7cefdb831e773adacec18127a7818259ac9def34668c8c3a29`。
- C信息嵌套：`results/autonomous_research_20261020/c_raw_information_v1/EXECUTION_LOCK.json`，SHA `5d1d9f4cf6189cb1d9057d2b91cce687275c3dbfa66b5dc93afbcebce122ac1b`。
- C整域留出：`results/autonomous_research_20261020/reference_transfer_v1/EXECUTION_LOCK.json`，SHA `7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda`；416拟合已完成，原科学锁不因工程续段改变。

## 解释与下一轮边界

**优势：**已有匹配控制已能否定若干过强故事，包括“只要增加参考交互就有效”“冻结或零初始化保证不损伤基线”“支持拟合成功保证未来适配”“总体平均改善即广泛个体改善”。同辅助、同参数化、源均值、错配、强H及整域留出的反例都必须继承。

**劣势与风险：**旧N5/N6/SAED/N43/N45/N46各沿其既有加工SOH协议；N36调制/读出与observer明确使用旧L。不能默认它们彼此同锁，也不能把其MAPE改变量搬作C-v1有效性证据。旧L的4×300曲线与C的2×3×150分相VIQ/point-valid合同也不同，同名“参考”并非相同数值输入。C-v1是提供运行容量代理，源验证与source整域held亦是不同队列/统计合同，不跨表拼显著性、不以重分角色抹去曝光。旧L的上游风险不因共享输入抵消；参考、M或latent仍可能携带协议/域线索，名称及重构loss都不能识别物理因果。

置信度：上述实现和完成/未启动状态的证据为**高**（固定源码、锁及已存决定相互对应）；对失败原因、真实部署和独立物理状态的解释为**低**，现有实验没有完成这些识别。本文件不重新查全领域文献，不声称整个仓库不存在其他方法，也不授权重开旧STOP、追加训练或新门槛。

下一轮只有在信息合同、需要解决的已观察限制、与上述函数图的差别及可证伪主张均具体后才有可评议对象；“更先进网络”“共享/个体”“基线保护”“去偏”等词本身不是创新证明。本次新增训练、模型调用、真实数据/预测数组读取、优化更新及Git写操作均为0。
