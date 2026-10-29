# 文献检索范围、证据覆盖与日期纠正（截断2026-10-29）

**本交付是有范围的来源核查，不是数据库穷尽综述。** `PAPERS_MATRIX.csv` 记录34条唯一标识：31条电池Mamba相关、3条相邻非Mamba。31条中包括附件23条、MR-Mamba日期边界条目及7条定向扩展。题名、作者与日期尽量取DOI注册机构、出版社、作者预印本；窗口/划分/推理信息没有证据时保留UNKNOWN，不从论文标题推导其实现。

## 实际检索来源与失败边界

- 真正运行了“双引擎论文搜索”默认流程：OpenAlex与AnySearch Academic并行。第一次在受限沙箱中socket被拒；仅对公开学术元数据的同一授权只读请求改用可联网环境后执行成功。
- 此次查询为 `Mamba battery state health remaining useful life`。原适配器报告OpenAlex原60条、去重后53条，最终返回候选30条；AnySearch适配器返回0条，交叉匹配为0。**这不等于AnySearch全库没有文献，也不能写为两引擎交叉验证成功。** 该接口返回/解析的限制未独立诊断；元数据中`dual_engine_cross_validated=False`据实保留。
- 实际尝试Google Search URL。浏览工具不能访问；正常只读HTTP获得200，但内容为要求JavaScript的访问页，无可验证外部结果链接。未执行其JavaScript、绕过挑战或将访问页称为检索结果。因此不能声称完成Google/Google Scholar系统检索。
- 补充使用可用网页搜索工具定向DOI/标题查询，回到ScienceDirect、IEEE Xplore、Springer/Crossmark、MDPI/作者机构仓储、arXiv原页及Crossref原JSON核实。Crossref初次批量请求出现429，随后低频逐项重试成功；429没有被解释为论文不存在。
- Crossref快照共32条成功记录（含邻接理论/方法条目，不全都进入34行矩阵）。中文电源技术DOI在Crossref返回404，但其期刊原页明确题名、作者、2026-08-20日期和卷页；不据Crossref单源404判定论文不存在。
- 未获得WoS/Scopus订阅或完整Google Scholar引文导出；只进行了有限的出版社引用片段/近邻扩展，没有完成全部前向引文闭包。不能把检索时显示的二级网站“Published x months ago”当作正式发表日期。

## 定向扩展与排除

扩展保留了PhyMamba（2026预印本）、PIGMNet、早期RUL-SSM（2024，前300圈）、Mamba-MoE、缺失数据船用电池TDCN-Mamba、MFMamba-UKF SOC、BiMamba-SCMoE SOC。它们覆盖RUL、SOH/短多步、SOC与跨模态边界，而不是只找支持拟提方案的论文。

检索中出现飞机发动机RUL、轴承寿命、CNN-DNN电池但没有Mamba等结果，未仅因关键词接近而纳入。`DCM-Net`搜索出现多个医学图像分割/手术识别同名GitHub仓库，均未绑定为电池DCM-Net作者代码。无可认证作者仓库的字段保持UNKNOWN，UNKNOWN不等于作者从未公开代码。

## 日期与题名的实质纠正

| 条目 | 已核事实 | 本矩阵处理 |
| --- | --- | --- |
| SambaMixer | arXiv初版2024-10-31；正式IEEE DOI为10.1109/ACCESS.2024.3524321，Crossref刊年2025 | 合并预印本和正式记录，不按两篇计数；没有把DOI中的2024等同刊年 |
| MambaPhysX | 正式题名为Robust battery state-of-health estimation from two-stage constant-current–constant-voltage charging records using physics-inspired learning | 工作昵称与正式题名分列 |
| Mamba2-MoCAE-CNN | 正式题名为A hybrid neural network architecture for lithium-ion battery remaining useful life prediction | 不把昵称当成注册题名 |
| HSSA | 网上日期2026-05-29；卷期12(6)属于6月 | 分别记online和卷期，不将6月当首次公开日 |
| CA-Mamba2 | Crossref/Crossmark first-online2026-07-09；期刊网页History写2026-07-13；卷期2026-09 | 并列披露，二者均早于截断；不消除来源不一致 |
| MR-Mamba | 期刊卷176日期2026-10-30；Crossref只给10月，DOI记录创建2026-07-07；当前出版社摘要可访问 | 标记FUTURE_ISSUE_ONLINE_DATE_UNKNOWN，不称10-29前已正式出刊，也不仅凭未来issue就断言当时没有可获得prior art |
| MSP-Mamba | Crossref卷期2026-11，DOI创建2026-07-13；当前出版社摘要可访问，online日期未核实 | 与MR同样保留边界；附件将其笼统列为2026已发表须加限制 |
| BiMamba-SCMoE SOC | 出版社卷340日期2025-12-15，搜索中的NatureIndex显示11-15 | 采用出版社issue，保留冲突说明 |
| Diagnostic forecasting | 注册题名Diagnostic forecasting of battery degradation through contrastive learning，online2025-09-29 | 修正附件简称，出版社登录跳转导致方法未完全获取 |

**Crossref `created` 是DOI记录建立时间，不是在线发表日期。** 矩阵单独保留此字段用于审计，绝不据此推断正式出版。MR/MSP的准确在线可用时间尚UNKNOWN；把它们作为新颖性警戒邻居比声称无先例更保守，但不能用其未来刊期做正式既刊统计。

主要日期来源：[CA出版社History](https://journal.hep.com.cn/fcse/EN/10.1007/s11705-026-2687-x)、[CA Crossmark](https://crossmark.crossref.org/dialog/?doi=10.1007%2Fs11705-026-2687-x)、[MR出版社](https://www.sciencedirect.com/science/article/abs/pii/S2352152X26030094)、[MSP出版社](https://www.sciencedirect.com/science/article/pii/S2352152X2603135X)、[HSSA出版社](https://www.mdpi.com/2313-0105/12/6/196)、[中文期刊原页](https://manu70.magtech.com.cn/dyjs/EN/10.3969/j.issn.1002-087X.2026.08.013)。每条DOI原JSON的可复查URL另列于CSV。

## 任务分类与信息边界

T=基于已观测片段的SOH/容量估计或短多步；R=RUL/寿命；C=SOC；X=额外测量模态；F_UNVERIFIED表示标题/摘要涉及长轨迹但尚未核准“BoL前100条到全部未来、推理不再读未来VIQ”的合同。**不能将F_UNVERIFIED统计为已认证F，也不能反过来说所有现有电池Mamba都没有解决F。**

当前矩阵没有把任何电池Mamba的摘要分数直接放到PCSA的native MAE排名。BatteryMFormer是最接近的前缀轨迹竞争者；Li2025是另一观测/坐标合同的参数化整曲线预测。已观测一整段后的many-to-one SOH、滚动100窗口预测未来H步、从BoL100预测不再观测的整段未来，是三类不同任务。

PhyMamba是此次必须补入的直接方法邻居。原作者全文§III/Algorithm1先从BMS编码生成6维老化参数，再以其调制第二Mamba的delta；§IV的输入是截至当前c的滚动100记录，输出H=10/20/30，表IV另列50，固定H线性头加sigmoid。它不是BoL100后不再观测的完整F，但已覆盖“隐式老化特征调制选择性状态更新”的基本思路，不能忽略。[原作者全文](https://arxiv.org/html/2608.27978v1)

HSSA确有额外EIS测量，不能用于核心VIQ/SOH的同信息比较。U-H-Mamba的virtual impedance则是作者所述派生proxy，不能仅因名字包含impedance就断言必须额外EIS传感器。是否使用了部署时额外字段必须逐字段审查。

## 证据强度、优势与风险

- 元数据经Crossref与出版社/作者原页一致核对的具体字段，置信度高；精确在线日期缺失或来源冲突则保留UNKNOWN/冲突。
- 只读摘要得到的网络模块和任务分类为初步证据，置信度中；精确窗口、切分、标准化、未来辅助信息与真实推理函数，在缺少正文/代码时置信度低，不能从标题补齐。
- MambaLithium、RUL-Mamba、SambaMixer及PhyMamba的源码/选定方法部分由并行模块审计补证，详见MODULE_LEVEL_AUDIT.md；本CSV中的“REPO_LINK_ONLY”表示本地图条目不单独宣称完成全仓库审核。
- 优势：DOI去重、昵称与正式题名分列、日期分层、保留不利邻居、输入与输出任务不混排。风险：全文付费/网页限制、代码不全、论文协议不足、搜索引擎覆盖偏差，以及2026条目在线/卷期日期不一致。它不支持“首次Mamba电池网络”或“仅凭多模块拼接即新颖”的结论。

## 本地证据与复算

私有literature目录保留原Crossref JSON、双引擎原返回、Google访问尝试、元数据抓取/建表脚本和MAP_BUILD_RECEIPT。公开CSV仅题名、作者、DOI/原页、任务/机制摘要、证据状态，不上传整篇论文、完整摘要或任何本地电池数据。文件完整性哈希与数量见同目录生成凭证；这是来源完整性证据，不是对论文结果的实验复现。

本P0地图没有拟合模型、读取真实test标签、调超参数或更改PCSA数据合同。后续P1/P2须独立登记矩阵；任何正负结果均不得反向筛掉这张地图中的竞争工作。
