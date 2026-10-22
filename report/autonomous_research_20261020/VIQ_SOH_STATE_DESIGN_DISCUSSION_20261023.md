# VIQ＋SOH前100记录：受观测约束的退化预测状态构想

2026-10-23。状态：概念方案与有界原文/实现核对，**没有新增训练、性能结果、执行锁或正式矩阵**。用户最新约束为仅使用前100记录VIQ与SOH，不以化学体系、温度、工况标签或数据集身份作部署输入。本稿不恢复已停止的calendar响应路线，不借该路线含type/SOC/T的基线结果证明本信息预算下的优势，也不解封outer。

## 核心问题及可写假设

可以从早期电信号学习未来SOH的条件预测器；但“能输出完整轨迹”不等于前100记录唯一决定个体未来。未来未观察负载、温度、训练覆盖、观测噪声和估计误差都影响结果，不能把全部误差归于backbone。没有工况标签也不表示信号没有工况信息，I本身就是部分已观测负载，V/Q还混有状态、体系和温度等影响。

真正可检验的假设是：**在同一VIQ＋SOH预算下，让低维状态接受自身曲线观测及跨记录演化的联合约束，能否比直接历史编码或普通latent rollout更好地保留跨域预测信息？** 目标先称“有电池先验约束的预测隐状态”，不将普通latent直接命名为LLI、LAM、SEI或温度。

## 已核一手依据与近邻

1. Li等，Nature Communications 2025，*The importance of degradation mode analysis in parameterising lifetime prediction models of lithium-ion battery degradation*，DOI10.1038/s41467-025-57968-3。不同退化模型可同样较好拟合容量、阻抗及低倍率电压，但对退化模式的解释不同。它支持非唯一性风险，不证明观测无预测价值。原文：https://www.nature.com/articles/s41467-025-57968-3 。
2. Che等，Joule2025，*Diagnostic-free onboard battery health assessment*，DOI10.1016/j.joule.2025.102010。已有电信号→受DVA约束的电极隐状态→诊断/预测的框架，其物理命名有半电池OCP及参考诊断数据支撑；不能将相同串联视为本项目新颖性，也不能假设其轻微微调条件等于跨体系零标签泛化。作者原文：https://web.mit.edu/bazant/www/papers/pdf/Che_Braatz_2025_Joule_diagnostic-free_battery_assessment.pdf 。
3. Che等，Energy & Environmental Science2026，*Battery aging assessment: from critical insights to enhanced diagnosis*，DOI10.1039/D5EE06439B。本轮实际检索核到出版商结果/方法文本，未逐页读取SI或运行代码；已包含倍率适配与机理模型残差校正，故“加倍率适配/残差补偿”也不是空白。https://pubs.rsc.org/en/content/articlehtml/2026/ee/d5ee06439b 。
4. Janny等，ICLR2024，*Space and time continuous physics simulation from partial observations*。方法代理实际核作者正文核心及官方train.py、continuous_GNN.py，保留“观测空间与潜在演化空间不同”的启发；原任务/可观测性假设和未来物理观测监督不能直接移给电池长程外推。正式入口：https://proceedings.iclr.cc/paper_files/paper/2024/hash/5ce3a49415f78db65a714b4f05c62f4e-Abstract-Conference.html 。
5. Lim/See，arXiv2026，*World Model for Battery Degradation Prediction Under Non-Stationary Aging*，2603.10527。本轮读HTML方法段，未核官方实现或认证复现；该预印本已有V/I/T编码、潜状态递推和SOH读出，使用30记录滑窗预测80记录，不能当成前100固定起点完整寿命任务的等信息成绩，亦未据此认定正式顶会发表。https://arxiv.org/html/2603.10527v1 。

## 候选结构：参考条件观测器与预测状态估计

保留现有强局部曲线编码、有效mask、本电池SOH锚定；不同时换标签、损失定义和主干。这里是候选结构职责，不是已完成的模型，更不是当前立项通过。

- **参考表型c：**从自身早期参考推断，保留绝对电压/容量轮廓。沿用N36时必须保持标准化后最早五固定槽位、带mask的25/75 winsorized均值；不是最后五有效记录。c不被直接称为纯化学或制造参数。
- **低维预测状态z_n：**描述与SOH及曲线变化相关的历史演化，不以SOH相等强制z相等。
- **个体演化参数a：**从可观测前缀推断的小参数向量，控制共享状态更新函数F；通用是F的共享参数/结构，特有是c、a及当前z，不依赖外部域标签。
- **观测模型O：**使用c、预测状态及已观测I来解释当前V/Q形态。它不是未经验证的OCV方程，也不把观测残差全部归为退化。

概念步骤为：先由上一状态预测z_n^-，以O预测该记录的V/Q，再用真实已观测V/Q与该预测的残差、已观测SOH残差更新z_n。该“观测残差”是状态估计中的校正量，不是对未来预测误差作在线校准；未来真实误差不被读取。

训练时用第k记录之前的信息推断状态、c/a，在k+1..100已观测区间作短程观测预测与状态传播检验。每个截断点的a都必须仅从≤k推断，不能先看完整100记录再声称k起点预测。曲线重建目标不能完整直通输入到解码器；须用跨记录预测或遮挡且有合法点支持的片段，排除简单插值/复制捷径。

第100记录以后停止真实观测更新，只按共享F及前缀推断的a作开放环传播。最终SOH使用本电池最后有效历史锚定：预测SOH100+h=已观测SOH100+G(z100+h)−G(z100)。这明确区分“利用已观测曲线估计状态”和“没有新测量时预测状态”，不假装已知未来I/T。得到的是给定前缀和训练使用分布的条件预测，无法保证任意未来工况切换下的唯一个体轨迹。

不对观测SOH逐点硬单调，不用未知体系的固定半电池OCP，不按相同SOH强行对齐全部电池latent。状态平滑、低维和小幅更新如采用，只能是可被消融的软归纳偏置，允许阶段变化；其有效性未验证。前缀辅助学习本身也不作为新颖性。

## 当前实现的硬边界

执行代理本轮复用既有数据审计并补核五个源码，没有读取真实数值。旧输入为charge150＋discharge150的300固定槽，第四通道是合成索引，不是真实SOC/时间；I已除额定Ah，实际为C-rate，Q为分阶段容量Ah。原time_in_s只曾用于EE，最终曲线不含逐点时钟；canonical未保留逐点实测mask且有float16量化。因此不能在当前张量上直接加∫I dt、内阻、松弛或高精度IC/DV物理损失。额定容量参与预处理的依赖须显式记录，不因它存在就自动判泄漏。

另一次有界schema核实确认：N36 physical实际为SOH/CE/EE三槽，V4路径将CE/EE恒置零，forward仅消费curves/physical/mask/anchor，管理用battery_id/dataset/eol_index不进入预测图。因此用户对N36没有独立T/体系/工况标签输入的理解成立；不能误写为当前physical含八个外部特征。但I的C-rate转换依赖额定Ah，既有SOH生成还用额定容量及静态SOC窗口，属于加工数据定义，须与“原始物理单位输入”区分，不由此自动认证或否定真实前缀可用性。此次额外只核run_n1a_input_attribution.py一份源码及既有PHYSICAL_AND_LINEAGE_AUDIT，没有读数据值。

如果要在物理单位上作V/Q观测重建，先核实/补回所需点支持与单位；这不是重做全数据清洗的授权。本稿不实际改数据。暂时可用的是分阶段轮廓、参考与变化等观测统计先验，不能将其称为已验证电化学退化模式。若物理cycle索引未认证，n/h先称记录序号/偏移，不把连续ODE的自变量自动叫真实物理时间。

## 与旧PCSA的差别须怎样被验证

SAED0已有绝对/自参考，SAED3已有latent rollout及SOH率积分，N6已有未来SOH因子，N43已有参考变化/强SOH控制，N46已有前缀辅助学习与函数残差外推。单独重建、加ODE或改名world model都不足新颖性。相关原文亦已有物理latent框架。

本候选如果继续，真正需证明的是“参考条件观测方程约束的状态估计”和“共享演化＋个体参数化”是否在相同信息下各有独立价值。最低比较包括：强SOH-only、同信息VIQ＋SOH直接控制、普通latent rollout、同容量普通观测辅助学习，以及候选；主要消融围绕上述两个主张，不扫所有小层，也不因Mamba/ODE名字更先进就默认必要。所有臂都不能偷偷保留温度/域标签/外部physical字段。

必须报告总体、域、时距、逐电池及水平/残余风险；参考错配、参数扰动等诊断只有另行事前登记后才执行。当前不生成训练清单、不设事后阈值、不把本候选写成已验证机制。优势是状态职责及信息边界可检验；风险是参考/状态/测量因素仍可混杂，观测辅助任务可成功而预测无收益，复杂递推可弱于直接控制。对当前可观测性边界判断置信度高；对候选有效性与投稿新颖性置信度尚不足。
