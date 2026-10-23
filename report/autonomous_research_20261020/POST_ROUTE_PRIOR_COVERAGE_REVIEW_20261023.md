# 路由审计停止后的既有问题与机制覆盖图

2026-10-23。上下文为根已核发布的 `bf35c4f2fb41d1a713a424b9885f921933fda0e6` 及完整 `STOP_H_AUX_ROUTE_DIRECTION`；本次不刷新 Git/远端，不轮询已退出会话。本报告只读已保存报告、四个必要源码片段及 SAED3 两份聚合完成/门槛元数据，不读取电池数组、原始预测/标签、权重或逐电池风险CSV/JSON，不重算误差，不训练、评分或设计新矩阵。旧报告自带的个体案例不作为本说明证据，不转录其身份或风险值。

**最重要的校正：未来 latent 推进已经执行过；函数残差外推、基线保护和前缀辅助训练也已经执行过。近期某个问题资格没有晋级，不等于整个研究历史未做过相关任务；旧合同上的模型失败也不等于新合同的信息不存在。**

## 八组必要覆盖

|对象与状态|实际完成的“前缀→未来”对象|不能再称为未探索；仍未证明的部分|
|---|---|---|
|**1. N5/N5R/N5P与N6：几何诊断、oracle与可部署因子解码须分开**|N5原完整128点协议无效；后继 masked/oracle 诊断研究未来SOH几何、寿命与形状可预测性。N6已从历史主干预测8维形状、剩余寿命、首未来水平，以source PCA重建SOH形状、按**预测**寿命映射固定query，与direct路径作零初始化融合；另有因子辅助监督。四开发fold为2胜2负，保留混合结论。|“由前缀推断低维状态/个体因子，再解码完整未来SOH”不是空白。oracle可重构不等于因子可预测；预测首未来水平不是当前本电池锚点。N6没有生成未来cycle内VIQ，也没有凭因子名称识别物理状态。|
|**2. SAED家族与observer：两种不同的状态用法都执行过**|SAED0已有自早期参考差分。SAED3 `forward`205–239在历史编码后，按未来query循环 `latent←Norm(latent+transition(latent,h)·Δτ)`，输出非负rate并积为锚定SOH；现存完成回执为COMPLETE、screen FAIL。另一路observer仅在前100观测内作prior→观测/innovation→GRU posterior更新，最后/均值posterior进入Direct Head；8次P0完成STOP，条件P1未启动。|不能因observer没有100之后的rollout，就说全历史没有latent推进；也不能因SAED0某阶段M2/M3未启动，就说SAED没有动力学模型。SAED3推进的是任务latent与SOH率，不是未来实测VIQ或真实电化学状态。observer的完整个体演化参数/未来共享F方案只是讨论，不能把其P0写成该完整方案的失败。|
|**3. N43/N45/N46：强信息探针、future bank、前缀响应适配均已执行**|N43已比较多K的强SOH-only、曲线/OT摘要和普通Ridge/MLP；P4/P7包含共同SOH。N45以SOH前缀找源电池、借用源未来残差作固定混合，Gate A停止，学习型Gate B未训。N46由已观察的K50/K75支持误差，经低秩basis及GLS/ridge系数外推K100后残差；base另有前缀辅助loss，head对base隔离。N46实际screen完成并STOP_PRIMARY：对无辅助B0改善0.183912pp，对同辅助B1仅0.001952pp，未达0.03pp；各向同性等控制未过。|“共享预测器＋本电池系数”“支持误差→未来修正”“利用群体未来先验”“保护head→base梯度”不是新功能。源future监督/记忆不等于目标未来输入；支持拟合变好不保证未来适配。N45未训Adapter、N46确认C/N47均不能写成已失败或已验证。N43局部阳性与整体门槛失败要同时保留，不推出RAW普遍无信息。|
|**4. N36→C信息/整域留出→本轮路由：静态参考、冻结与强H保护均已覆盖**|N36旧L已做自身差分归因、参考低秩调制及冻结A后的无参考/池化/cross-attention读出；分别有实际32次联合及24次读出训练。C随后完成H/M/R/D信息32 fits与fold-local整域留出416 fits，均STOP。本轮再完成192 fits，ISOLATED两臂在匹配`t_H/T`保留旧强H的state/optimizer端点，显式训练合法H-only及融合读出；I_H控制额外H处理，I_MR/J_MR使用合并M/R，全部晋级失败。S_FUSED full MAE为I_H 0.138405、I_MR 0.183104、J_MR 0.172652，旧H_STRONG 0.136645。|不能再把“零初始化”“冻住旧主干”“参考只读出”“明确梯度隔离”“同epoch合法H-only功能比较”称为尚未测试。保护H并不保证新增残差有益。本轮共同epoch `d_J=-0.001889377,s_J=0.037641301`，只是风险差；不证明表征损伤。M与R合并未分离，且没有J_H，不能由J/I差声称MR特异反馈；也不能用此图解释原416次模型的唯一失败原因。|
|**5. FUNCTION_POSTERIOR：具体新论文仅资格；标准函数先验已有执行**|FVIMC仅做原文与5个官方源码资格，不晋级、不新增fit；其核心是函数分布近似推断，不是已证明近端个体化/远端回归群体的网络。此前calendar已完成共享条件趋势、锚定差分核BLOCK_GP和直接强模型；后继source OOF也实际复用了GP。|不能说从未使用群体函数先验/GP后验。也不能反向夸大：已执行BLOCK_GP以训练source残余构建条件后验块，测试四点历史作为prefix-kernel输入并使用锚点，**不是测试时把本电池四个前缀残差作为新观测再解一次个体GP后验**。N46的解析响应适配也不等同于完整函数分布后验。FVIMC没有实际本电池训练结果；它的资格停止不是概率预测整体被否定。|
|**6. PLANNED_OPERATION：iMOE候选资格未过；Kim给定计划任务并非未做**|iMOE/温度顺序路线仅原文/代码/目录资格，设定与实测未来条件、反馈触发时钟和资源完整性未通过，因此该候选没有训练矩阵。另一份完整Kim产品已做144＋99次不同正式fit，并追加固定TabPFN的12个context fit，覆盖history-only HF、过去类别HP、累计未来类别HC和有序未来前缀HO；后两轮同信息控制门槛或外部基线均未晋级。|不能把iMOE分支未训练写成全历史未比较未来计划；不能用Kim的类别情景条件证明任意真实未来I/T已知。Kim为提供记录顺序合同，不认证物理时钟，也不是同一latent接受多个随机顺序的反事实。非预见性/串接/非交换已有GRU/NODE/受控模型近邻，仅换SSM或“世界模型”名不足以区别。|
|**7. SPARSE_DIAGNOSTIC：早期语义不足，后来已有字段资格与匹配信息试验**|早期Cai原文资格指出剩余电荷与重循环容量不同，而当时四个第三D提供值不足对应其测量。**后来**已对固定120个source前缀的9列×4槽完成资格，五个响应d02/d12/cv0..2有支持；再完成30次五折OOF，Ridge/MLP匹配H/HR加入响应后full MAE分别恶化39.66%/18.57%，条件P1十次未启动。|不能继续写“额外RPT量从未可用/从未检验”。但新D0不是储后即时放电、C_CV不是CV-only，五个响应不是已识别的可逆/不可逆状态；字段完整不等于条件增量。此阴性限该提供产品、响应定义与两类学习器，不能推广为所有完整诊断、EIS或前100 VIQ无用。|
|**8. EIS：真实产品资格STOP，正式模型比较尚未发生**|24-cell/8-channel固定来源的当前EIS与历史/操作源产品实际读取，V1仅23/24达事前支持门；一次固定缓存同刻语义V2在放电run守卫停止。原108次正式Ridge/ET/MLP全部未启动，没有正式OOF或新权重；人工tiny fits单列，非正式结果。|不能称EIS条件信息无效、EIS模型失败或递推无用。该拟议任务本是给定**实测未来电流代理**的回顾性条件预测，不是起点可用计划，也不是当前VIQ+SOH-only。未完成资格的108预算保持未启动，不得以本覆盖图恢复它或把资格故障当成网络反例。|

上述旧族各用其自身RAW/SOH/physical及标签合同；N36旧L、C-v1运行容量代理、calendar提供第三RPT容量比与Kim提供Ah不能跨表排名或合并显著性。当前“仅前100 VIQ+SOH”的输入边界不能自动包含calendar的type/SOC/T、Kim计划、EIS未来电流或旧physical字段。

## 仍然未解决的问题：必须保留原竞争解释

1. **何种前缀观测在给定强容量历史后能稳定迁移到未来？** 旧N43/N36有局部阳性；C整域留出及当前受保护H之上M/R残差仍失败，尚不能区分测量窗口/支持域线索、尺度/优化、有限样本估计与真正预测信息不足。当前记录没有建立一种已识别的“支持去偏”机制，也没有证明该机制一定能改进。删mask、抹平电压或丢掉绝对水平未被认证为保持未来目标的变换。
2. **前缀拟合或潜状态更新为什么可用于开放环长期外推？** N6、SAED3、N46已经分别测试因子解码、latent推进、响应系数迁移；observer辅助prior预测也已测试，但未构成稳定未来收益。仍缺一条有具体观测依据、可被否定的支持→未来迁移假设。把状态命名为“健康”或把模块换为flow/SSM/NODE不会填补它；没有独立物理状态真值也不妨碍合法预测研究，只限制物理识别的主张。
3. **如何在同一合法信息预算下同时控制近端、远期和个体风险？** calendar GP与MLP的窗口取舍、Kim固定TabPFN近端较GRU好而全程/远期差、N36参考读出部分τ反向及C信息/路由近端反例都实际存在，但合同与支持不同，不能合并成一个已识别的共同成因。差分锚定不保证远期残余回零是已保存的核解析性质，不是已证明实际错误来自该极限；强制回群体也可能删掉持久个体差异。

在未知后续操作下，prefix-only预测所学的是所观测分布下的条件未来，而不是同一前缀唯一决定的不可逆轨迹。这不使边际预测无效；只是不能用不可得的未来实现值为模型补信息。若改成给定未来指令或反馈策略任务，必须明确它是另一信息合同，不能拿该任务胜出替当前VIQ+SOH-only模型晋级。

## 任何下一模型都必须满足的实质不同条件

- **明确函数图和对象。** 说明是预测SOH因子、未来latent/rate、未来观测、函数后验还是残差；逐项指出相对N6/SAED3/N46/N36及本轮路由改变了哪条推理/梯度路径。若确有未来推进，须写出100之后状态如何传播及读出，不能只有prefix posterior接Direct Head。反之，Direct Head并不因不是rollout就失去有效性。
- **把真正新增假设与已有标准操作分开。** 零初始化、stop-gradient、冻结、低秩、普通层级收缩、GP条件化、检索和逐query校正已有直接执行或方法近邻。新增不确定性名称不能代替实际函数分布与推断目标；新增物理先验只能使用已认证的VIQ坐标/单位/可得量，不把存储区间当SOC或物理时间。未来VIQ生成再估容量的完整两阶段执行在本次有限范围**未确认**；这不是全历史不存在或文献新颖性的证明，也不自动获得立项资格。
- **超过真正同信息强参照。** 必须保留强历史共享预测器/直接函数及信息和参数化控制；不能只胜被M/R拉坏的HM、只胜无辅助B0，或以冻结/新epoch选择的差解释全部收益。已有192路由已否定“保护强H便足够”的当前简单主张。具体创新贡献需要其对应的必要消融，不能以完成许多baseline代替。
- **继承反例与真实停止边界。** 保留近端/远期、域、种子及电池支持，不凭结果挑阈值、响应、子域或新split。未晋级分支不是自动研究禁区，但重立项必须有区别于旧失败的新证据和新假设，而不是原预算换名恢复。本文没有候选结构、执行清单、新阈值或训练授权变更。

## 本次源码核查与精确身份

本次新读源码仅四份，均未执行：

|源码及关键位置|当前SHA256|
|---|---|
|`scripts/run_n6_factorized_decoder.py:198`、`:233`，预测因子/PCA/query解码与direct融合|`b94850d358d4bc33f31ba5f7e780464964c0a6a2c52cc2ddc15b745094ae2da2`|
|`src/models/saed3_electrochemical_dynamics/model.py:205`，未来latent/rate/integration|`8d5eb1110dec6790178471f20aae8b2a2bad52e1a217a9fe8c52eeeec4e0a64d`|
|`src/models/observation_state_audit/model.py:65`、`:96`，prefix更新与Direct Head|`fec42f55c974f12cca2cbb5d27ba87cf8f6b85cef2697040138d6a6d956a4bcb`|
|`scripts/autonomous_research_20261020/calendar_baseline_models.py:304`、`:380`、`:470`，source后验块与预测|`3dec1ef7db19913646d9535ecb253ba1d42a7335a48dc657bad3cefbab87de5e`|

SAED3 `SAED3_COMPLETION.json` / `SAED3_SCREEN_GATE.json` SHA分别为 `da70ddd2224a46dd4fd99f082fd3746add9dc633ef7d7ef963411b130474576e` / `e43127c504c9d83f6ca3cb0febfbfb53924fa891761833821dc954c5a628e704`，仅核聚合状态，不重算其旧screen。其它旧forward/损失和执行边界复用既有逐字节审查，**没有声称本次全栈独立复现N5、N43、N45、N46、N36或整个SAED族**。

主要报告证据如下，均为本次实际读取的本地原字节身份；不引用逐电池身份或数值：

|相对本目录的报告|SHA256|
|---|---|
|[旧机制图](OLD_MECHANISM_DIFFERENCE_MAP_20261023.md)|`0d27d7fb33eeb05c4b136a06fda8e6f467ddd9852c62badd98b543539bbee155`|
|[旧生成/辅助边界](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)|`2877a5c8cdeb706d5072aac0aabc99a8aa83153ab1d3a67bdb480254666de81c`|
|[函数后验资格](FUNCTION_POSTERIOR_METHOD_QUALIFICATION.md)|`1cb2b7065a817c885777c5a3508b9a027e46d53a1adf08f8e1d0c66e35a4b830`|
|[计划操作资格](PLANNED_OPERATION_QUALIFICATION_DECISION.md)|`02e3700f76399b850e626ce156666f2930a052e4a62dcf739223b24b41644d1a`|
|[稀疏诊断原问题](SPARSE_DIAGNOSTIC_PROBLEM_QUALIFICATION.md)|`0f3c9921f4074dbf0a2e9e7293583518abb3dc3d1f5ef9f5d28931df18affdc2`|
|[后继诊断字段OOF结果](calendar_within_diagnostic_information_oof_v1/RESULTS.md)|`b08a7ccb291e81ac59ddc9912c36f481d658e7d78245a282cf12ee107850d345`|
|[Kim信息控制](kim_information_controls_v1/RESULTS.md)|`f7645ad614e397c9d0acbf86d1e267954ca053210f2a01dd1ed37dbb475a342b`|
|[Kim固定TabPFN结果](kim_tabpfn_source_v1/RESULTS.md)|`f496eaa61ec8abd13a1cdafe2ed2fc3e034dde9ba885fa008913b4dfa706f661`|
|[EIS资格最终决定](EIS_SOURCE_QUALIFICATION_FINAL_DECISION.md)|`4384be3bad3f1ff069679db8cafd62d4f413eb2920e811a6d3f92fb15a87199d`|
|[本轮路由结果](h_aux_route_audit_v1/RESULTS_REPORT.md)|`546e99af08c445d0a6665d0f648d85c397623f096ddfa29802577e6c48a72f15`|

另外实际查阅calendar强基线报告、诊断九字段资格、锚定差分解析说明及已存创新近邻报告用于校正时间线，不新增文献获取或模型实测。不存在的旧路径已改定位现存报告，没有据“某文件名不存在”推断实验不存在。

**优势：**已执行的功能、仅资格的论文、未启动的模型与因数据合同停止的路线被分开，能阻止换名重复。**风险：**有限覆盖与历史开发暴露仍在，旧L/C/日历/计划任务不能共同识别一个物理失败原因。实现/执行状态的置信度高；失败原因、下一模型必要性和潜在效果仍低或未验证。未解决问题清单不是任何候选已通过的证据，CCF B/A目标尚未完成。
