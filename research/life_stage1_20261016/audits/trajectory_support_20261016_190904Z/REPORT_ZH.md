# N46目标定义、mask与固定horizon支持审计

审计完成时间：2026-10-16 19:21 UTC。**本次去重的576条已曝光开发记录，在目标序号5000处支持数为0；最长mask支持到4904。** 远期风险由不同大小的可评价子群构成，现有全未来MAPE不能解释成所有电池都获得了到5000的验证。该结论不预设数据泄漏，不证明信息性删失，也不改变N46分数、gate或STOP_PRIMARY决定。

本轮只执行目标/支持统计，不训练、不导入项目模型、不加载权重、不推理或计算误差、不重新物化corpus、不读取额外测试集、不发布文件。仅向我方新审计目录写代码、合成测试日志和聚合统计；没有导出逐电池身份、数值标签、预测或私有输入路径/哈希清单。

## 1. 样本、角色与身份核验

已有N46完成记录为四个source-internal任务、seed2024：32核心神经fit、20神经参考fit、16解析Ridge拟合。当前研究状态为STOP_PRIMARY_PENDING_EVIDENCE_FOR_NEW_PROPOSAL；本次不恢复任何训练。19:09 UTC未发现N46 runner，瞬时CPU约4%、可用内存12.46GiB；本审计采用CPU单线程、无GPU。

| 排除outer域 | 已曝光inner域 | source train | source validation | inner |
|---|---|---:|---:|---:|
| HUST | ISU_ILCC | 352 | 38 | 142 |
| ISU_ILCC | MATR | 299 | 32 | 103 |
| RWTH | Stanford_2 | 386 | 41 | 101 |
| MATR | Tongji | 365 | 39 | 69 |

四份实际fold文件字节身份、各自split文件及三种角色的完整ID集合均与活动E02锁一致；N46 runner、N46公共读取/评价代码、N14角色代码、N1目标代码、N32 Dataset和fold物化代码的登记哈希核验通过。canonical MANIFEST自身身份及其声明的canonical corpus身份与N46锁一致；本次没有重新打开或哈希主canonical corpus。四fold未找到独立的`.manifest.json`物化戳，因此这一附加层的戳核验记为不可用，而非PASS；输入身份依据为N46登记的实际fold哈希与split/角色一致性。

计算仅在每fold原split为train/val的行上进行，再分为source train/validation和已曝光inner。每fold排除test及outer整域。压缩NPZ的哈希读取涉及整份归档字节，ZIP seek也可能解压跳过的行；因此不声称OS从未经过outer字节，但outer行没有被转换成数值目标数组、纳入统计或评分。没有打开其他corpus。

共1967次角色出现，按canonical battery_id跨fold去重为576条，移除1391次重复出现；重复身份的目标、mask、eol_index、SOH前缀及前缀mask逐项一致。表中n是记录身份数，不是已经经物理序列号认证的独立电芯数；不同ID是否对应同一物理电芯仍未知。联合体覆盖十个锂电域，全部已在这些历史开发任务中作为source或inner出现，不能称为新的未触碰确认集。

## 2. 目标、mask与终点究竟是什么

**坐标。** 输入是SOH序列前100个位置；future从zero-based index100开始，即一基目标序号101，数组最后index4999即序号5000。未来共4900个位置，不是额外预测5000步。本报告的H始终指处理后SOH数组的一基位置。现有corpus没有原始cycle_numbers映射，不能认证H等同原始循环编号或等效全循环；原CSV字段名physical_cycle的限制另见COORDINATE_CLARIFICATION.md。

**构建链。** 当前可追溯代码依次为：旧family-exclusive corpus → `scripts/build_pcsa_clean_canonical_corpus.py`逐记录复制目标/mask → `scripts/build_paper_canonical_corpus.py`合并canonical → `src/paper_bdtf/core.py`按Li-ion身份和split复制fold → N14剪除outer/test → N46 Dataset。canonical准入要求可见前缀至少100且存在index>=100的目标。canonical和fold两层均没有用模型输出补全SOH目标。

当前上游`third_party/BatteryMFormer/data_provider/data_loader_soh_optimized.py:819`读取处理后文件的SOH数组，令L=len(SOH)，以零数组承载编码目标，并将可用前缀长度之后、L之前的mask置真；L之后mask为假。SOH编码为(SOH−0.8)/0.2，本轮锂电域的反编码为real_SOH=0.8+0.2×encoded。第100位置可见的样本对应future mask从index100开始。实际576条记录的mask首个有效位置均为101，SOH输入与目标前100位全部一致。

**eol_index。** `scripts/build_paper_canonical_corpus.py:67`取mask最后真位置，`derived_eol=last_true_zero_based_index+1`，并覆盖原eol_index。576/576条均与该定义一致。因此eol_index是支持边界L；不能仅凭字段名把它当成独立测得的EOL事件。末端real_SOH也并非统一等于0.8：例如HUST末端最大约0.80877，SNL约0.81792，Tongji约1.06420。上述数值是已存目标的描述，不能单独判断终止原因或认定标签错误。

**填充值。** L之后共有2,382,579个尾部位置，编码值全部为0，对应反编码SOH0.8，但mask全假，不进入现有N46损失/评分。这是数值padding，不是额外观测，也不能据零编码构造EOL事件。另有ISU_ILCC两条记录的末端mask真目标为real_SOH=0，现有评价阈值排除这2个点；mask真目标未发现非有限数。没有修改这些值，也未重算模型分数。

**插值与处理。** N46将128个预测query输出线性插值到5000位置；这是预测插值，不是把缺失目标插值后纳入评价。训练query索引为rint(linspace(100,4999,128))，推断grid沿用原FP32浮点linspace，已有取整差异保持不变。当前上游`process_scripts/generate_soh.py`还包含尖峰修补、按阈值截断、末端健康度过滤，以及最多50圈线性外推；其使用原cycle_number截断列表的坐标也需原始映射才能核实。这个生成脚本及canonical构建器未被N46源代码执行锁登记；本轮没有重读原始SOH文件或复跑处理，因此不能证明每条现有目标具体由哪一版处理生成，更不能把所有mask真点认证为原始实测。

## 3. 固定H覆盖与同一记录群体

以下为N46评价合法目标数，即mask真且real_SOH>0.01；H是目标序号。未用任何模型分数挑选H，完整预定网格为101/200/500/1000/1001/1500/2000/3000/4000/5000，全部结果见fixed_horizon_support.csv。

| 来源 | n | H200 | H500 | H1000 | H1500 | H2000 | H3000 | H4000 | H5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CALCE | 5 | 5 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| HUST | 44 | 44 | 44 | 44 | 37 | 17 | 0 | 0 | 0 |
| ISU_ILCC | 142 | 141 | 115 | 46 | 32 | 22 | 12 | 3 | 0 |
| MATR | 103 | 103 | 82 | 16 | 7 | 2 | 0 | 0 | 0 |
| MICH | 30 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| RWTH | 48 | 48 | 48 | 0 | 0 | 0 | 0 | 0 | 0 |
| SNL | 32 | 31 | 17 | 5 | 5 | 5 | 3 | 0 | 0 |
| Stanford_2 | 101 | 101 | 96 | 7 | 0 | 0 | 0 | 0 | 0 |
| Tongji | 69 | 67 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| UL_PUR | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 合计 | 576 | 570 | 406 | 118 | 81 | 46 | 15 | 3 | 0 |

H101为576，H1001为118。H1000的118条中有HUST44、ISU46、MATR16、SNL5、Stanford7；H2000只剩四域46条，H3000只剩ISU12+SNL3，H4000只剩ISU3，H5000没有任何可评价记录。因此不同远期指标不仅记录数量不同，域组成也不同；等域平均若只对仍有支持域计算，平均对象也随H变化。本次仅描述支持，不重算任何指标。

在本次固定网格上，“H处有效”的数量均等于“同一记录在全部预定h<=H处有效”的交集数量，也等于“同一记录101..H每个位置都有评价支持”的数量。因此表格同时给出每个最大H对应的共同连续支持群体大小；不能把H200群体与H2000群体当成同一全体。若强制同一群体比较至H2000，本联合体只有46条；至H5000共同群体为空。这是支持描述，不构成建议按已曝光结果挑选H或重新选择模型。

最长mask支持位置4904，出现在ISU_ILCC；各域最长为CALCE829、HUST2739、MATR2239、MICH457、RWTH782、SNL3197、Stanford1187、Tongji580、UL_PUR261。最后三个训练query索引4922/4960/4999（一基4923/4961/5000）均超出本联合体支持边界，没有对应目标监督；不据此推断模型输出行为或修改其结构。

既有N46_HORIZON_HARM_REVIEW.csv中的1001+窗口支持为ISU46/142、MATR16/103、Stanford7/101、Tongji0/69，本轮直接引用，没有重算其分段误差或控制比较。窗口“至少有一个合法点”与固定H是不同定义，例如MATR在H500有82条，而既有501–1000窗口有81条。既有N5R已审计mask结构和eol边界，既有SOURCE_MASKED_RISK_MASS_AUDIT已给出点归一化训练损失与逐电池指标的区别；本轮没有重跑其几何分析、批采样或模型实验。

## 4. 必须分开的三个风险目标

1. **已有轨迹支持上的风险。** N46对每条记录在index>=100、mask真且real_SOH>0.01的已有目标上平均误差，再逐域平均。这对应各记录自身已有目标区间；这些区间长度和末端不同，且目标可能经过处理，不能无条件称为原始实测轨迹风险。
2. **固定H可观测子群风险。** 只针对H处有合法目标的记录。不同H对应不同子群；可比较的共同群体必须取交集并报告样本量。没有支持的域/记录应为不可评价，不能填零误差、预测值或EOL常数。576条全体在5000处的误差不能由现有支持识别。
3. **真实EOL事件目标。** 需要独立的物理失效定义、事件是否发生、最后实测时间、终止原因及处理/外推标记。现有eol_index和trajectory_mask不能单独提供这些变量。不得从缺失mask构造右删失，也不能因末端接近0.8就自动认定观察到了EOL。

现有训练为128-query点归一化masked MSE；有效query多的记录在batch内占更大系数质量，区别于逐电池、再等域的评价风险。这一代数差别已有报告，不是本轮发现的实现错误，也不意味着应立刻改损失或再开实验。

## 5. 仍不可识别及结果边界

- 每个mask真目标究竟来自原始实测、修补、插值或外推，以及真实观测是否早于支持末端；corpus没有逐点观测来源mask。
- 每条记录终止于EOL、行政停止、设备/数据故障还是其他原因；四fold均没有相应事件或终止原因成员。
- 处理后目标序号与原始cycle_number或等效全循环的一一映射，及跨不同battery_id的物理电芯同体关系。
- 健康度过滤、K100准入和有post100标签准入造成的总体选择范围；不在已有支持内的全电池风险、信息性删失机制或未见域保证。
- 当前上游生成脚本与历史预处理工件的逐版本执行身份；输入字节与N46锁一致不等于已验证原始数据到每个标签的全过程。

本审计不据上述未知预设泄漏或错标，不修复标签，不改变旧N46数值、控制和gate，也不把历史inner/outer重新包装为新确认集。下一项研究若讨论远期能力，应先锁定目标序号、支持群体和风险定义；真实事件或删失任务需要可追溯事件元数据后再单独设计。

## 6. 本地交付与验证

4项合成读取器测试通过（unittest 0.090秒），审计进程exit0；输入核验与聚合阶段0.359秒，CPU单线程，无GPU。四份源文件size/mtime前后一致。读取器不导入任何项目模块，逐行读取预先剪枝后的目标成员；没有打开模型、权重、原始PKL或额外corpus。

交付包括audit_support.py、test_audit_reader.py、AUDIT_PROTOCOL.json、COORDINATE_CLARIFICATION.md、AUDIT_DONE.json、ADDITIONAL_CHECKS.json，以及fixed_horizon_support.csv、coverage_patterns.csv、role_exposure_summary.csv、endpoint_and_padding_summary.csv和直接引用的existing_N46_segment_support_reference.csv。所有逐身份比较只在内存中执行，输出均为聚合数据。本轮不做Git提交或网络发布，先前被拒绝上传的私有清单保持本地且未重试。
