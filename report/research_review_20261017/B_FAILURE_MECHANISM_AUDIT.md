# B：历史失效机制与信息增量审计

**强 SOH-only/direct 函数预测应成为最低比较标准。现有证据没有确立 RAW、SSM carry、个体检索、解析残差适配或 SMHT 完整方案的稳定独立收益；同时也不能推出 RAW 无信息。** N36 delta-only 与 N43 SNL 同域早期曲线是必须保留的有限反例。

本次只读取既有源码、锁、报告及风险 CSV：**新增训练0、新推理0、新split0、新原始标签访问0，最终outer/test结果未打开**。未加载NPZ、PKL或权重。逐电池风险已经包含过去产生的评分，复算是只读工件一致性核验，不是新增模型评价。输入SHA及1329项1e-9容差检查见[B_EVIDENCE_INPUTS.json](B_EVIDENCE_INPUTS.json)；16个假设的支持/反例/范围见[B_HYPOTHESIS_EVIDENCE.csv](B_HYPOTHESIS_EVIDENCE.csv)。

## 1. 先区分三个问题

设S为合法SOH前缀，R为同前缀RAW，C为真实可观测条件，Y为未来轨迹。

1. **观测历史函数外推**：S直接预测Y。强SOH-only Ridge/MLP及直接函数基是下限。
2. **共享预测器残差外推**：从已训练模型在观测支持内的误差修正未来。N46属于这一问题；早期支持拟合改善不保证未来方向保持。
3. **给定SOH后的RAW条件增量**：固定S、数据和信息预算，以正确R对无R/null/错配R检验。进一步控制C，才能讨论个体退化前兆；R也可能编码材料、温度、施加电流和协议。

source-train future bank属于训练信息，不是待预测电池的观测。SOH-only强、某探针失败或某检索gate失败，均不能证明条件互信息为零。gate是预算/晋级规则，不等同统计显著性。

## 2. 协议必须分开

| 证据族 | 评价与选择 | 种子 | 信息边界与估计目标 |
|---|---|---|---|
| N1 | source-validation P1；SOH归因未开 | 2024 | 合法SOH作为输入，当时无硬anchor；不可当已完成归因 |
| SAED0–4R | 四fold source-validation、domain宏均值，同集选checkpoint | 单seed或三seed | RAW+SOH+anchor；source开发风险不能冒充独立跨域风险 |
| N33/N35/N36 | N14既有四source-internal tasks，source-val选，固定inner域评分 | 主要2024；N35另有8task×3seed | RAW+SOH、Direct128、物理cycle、real SOH；不同代参数化不完全相同 |
| N43主试验 | 同四inner域，K10/25/50/100 | Ridge确定性；MLP42/2024/3407 | P1=SOH；P4已含SOH+static+OT；P7再加工况 |
| N43条件子集 | 只在source-train内同域划分；相同cohort跨task复用 | 42/2024/3407 | 局部关联，不是独立未知dataset迁移 |
| N45/N46 | 同四inner域，415唯一电池，source-val选 | 2024 | 检索value特异性 / 共享模型残差未来迁移 |
| SMHT S0 | 所有40模型先完成source选择，再评价inner | 42/2024 | 只用SOH；query/dense/可逆层次/宽MLP |
| M8 | HUST source-train480电池的3折OOF，再划selection | 42/2024/3407 | 同K100 RAW+SOH；CE/EE0；CNN参数匹配；没有SOH-only组 |

四个inner域为ISU_ILCC/MATR/Stanford_2/Tongji，分别142/103/101/69块，总415块；source任务间训练电池重叠。M8的480块也来自重叠归档，不能与415相加当独立样本。四inner域已反复开发暴露；新split不能抹去历史暴露。

N33基线3.195469%、N35/N36基线3.195019%、N46基线3.467233%、M8 OOF1.x%来自不同执行/优化口径，**不跨表排名，不把均值差写成模块效应**。

## 3. SOH-only强，但正反证都要保留

N1 SOH attribution的真实状态是**SKIPPED**，并非零效应。[report/N1_SOH_INPUT_ATTRIBUTION.md:3](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/N1_SOH_INPUT_ATTRIBUTION.md:3)

N43从每电池表重算512个主试验单元。K100四域等权、MLP先含三seed：

| 模型 | SOH P1 MAPE % | SOH+static+OT P4 % | P4+工况 P7 % |
|---|---:|---:|---:|
| Ridge | 2.855154 | 7.682593 | 6.198526 |
| MLP | 2.951383 | 3.231753 | 3.394548 |

P4/P7包含共同SOH，不能误标RAW-only。共同cycle101+评分下，Ridge SOH由K10的4.991410%降至K100的2.855154%；缩短前缀确实更难，却没有使本轮OT获得稳定跨域增量。357/384 MLP到40epoch上限，负结果只能约束当前特征和预算，不能宣称RAW不可学习。来源：[scripts/n43_common.py:10](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/scripts/n43_common.py:10)、[results/n43/SIMPLE_BY_BATTERY.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n43/SIMPLE_BY_BATTERY.csv:1)、[results/n43/VERIFICATION.json:5](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n43/VERIFICATION.json:5)。

N46同轮SOH_MLP为2.827864%，P_FULL为3.283321%；FE按source-validation选择后2.923247%。说明不能仅要求击败弱SADT，不能把不同优化协议的历史BMF均值当模块归因对照。来源：[report/n46/SCREEN_AGGREGATE.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/n46/SCREEN_AGGREGATE.csv:1)。

**必须保留的反例一：N36 delta-only。** 从24个已有模型的逐电池风险重算：

| cell | 四域MAPE % |
|---|---:|
| A0 全RAW SADT | 3.195019 |
| A1 SOH-only matched | 2.939426 |
| A2 SOH+delta-only | 2.717899 |
| A4 delta+context joint | 2.964047 |
| A5 joint错配delta | 2.957133 |

A2对A1平均+0.221527pp，4/4域正、最小+0.052617pp。但对A0最坏MATR损害0.782345pp；P1稳定gate失败，A2同构null/错配和多seed闭环没有完成。A1 active690784、A2 active686336，公共history/head初始化对齐，编码器参数化仍不同，**不是严格只改变RAW是否正确的单因素干预**。A4不优于错配delta，不能宣称context互补。这是方向性反例，尚不足识别个体退化信息或自动开新训练。来源：[results/n36/P2/ALL_CELL_TASK_METRICS.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n36/P2/ALL_CELL_TASK_METRICS.csv:1)；参数/共有初始化见[results/n36/P2/A1/outer_HUST__inner_ISU_ILCC/seed2024/manifest.json:13](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n36/P2/A1/outer_HUST__inner_ISU_ILCC/seed2024/manifest.json:13)与[results/n36/P2/A2/outer_HUST__inner_ISU_ILCC/seed2024/manifest.json:13](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n36/P2/A2/outer_HUST__inner_ISU_ILCC/seed2024/manifest.json:13)。

**反例二：N43 SNL同域早期曲线。** 按cohort signature去重，每行3个cohort，不将不同task复用行计为独立fit：

| K | 模型 | SOH Q0 % | SOH+曲线 Q1 % | 真实材料 Q2 % | 错配材料 Q3 % |
|---|---|---:|---:|---:|---:|
| 10 | Ridge | 3.058874 | 1.874594 | 1.869805 | 1.872550 |
| 10 | MLP | 8.282611 | 5.246638 | 4.468659 | 4.557225 |
| 25 | Ridge | 2.734283 | 1.899532 | 1.895588 | 1.905663 |
| 25 | MLP | 7.240846 | 4.604610 | 4.317089 | 4.435504 |

Ridge显示曲线含同域可预测信息，材料附加差极小；MLP真实材料优于错配，但其SOH基线明显弱于Ridge。cohort间电池重叠，不是外部复制。材料/温度/倍率混杂未隔离，不能命名为同条件个体退化前兆。来源：[results/n43/CONDITION_SUBSET_RESULTS.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n43/CONDITION_SUBSET_RESULTS.csv:1)、[results/n43/CONDITION_SUBSET_SUMMARY.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n43/CONDITION_SUBSET_SUMMARY.csv:1)。

## 4. 局部支路和reference：容量、参数化与正确对应要拆开

| 审计 | 正向信号 | 必须同时报告的反例 | 边界 |
|---|---|---|---|
| N33 | C3对B0+0.018315pp | null本身+0.010253pp；C3最坏MATR损害0.07728pp；patch位置差近0 | 只限当前轻量支路 |
| SAED0 | self比A0+0.047162pp | global比self更好0.008985pp | 不能归因battery-specific早期reference |
| SAED1 causal | given R的RAW+0.023846pp | null容量支路解释约78.2%总体差；无R时RAW反而损害0.042270pp | 有交互不等于RAW单独必要 |
| SAED2A三seed | 同battery reference部分seed较好 | 对permuted方向跨seed不稳；同battery特异性=false | 不等同电化学初态识别 |
| SAED3R | 原H1单seed曾+0.055398pp | 三seed比等active参数H0PM仅+0.007068pp、1/3seed正 | 容量匹配后净差不稳 |
| SAED4/4R | 普通F2对capacity F0+0.050519pp、3seed正 | baseline-preserving local B2对B0−0.006895pp；horizon gate比local仅+0.002570pp、1/3seed正 | 正负路径均保留，不混不同路径均值 |

上述SAED都是source-validation选模风险，不能冒充独立未知域评价。证据：[results/n33_input_representation/P1/per_task_seed.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n33_input_representation/P1/per_task_seed.csv:1)、[results/saed0/summary_per_cell_fold_seed.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed0/summary_per_cell_fold_seed.csv:1)、[results/saed1_causal/DECISION.json:11](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed1_causal/DECISION.json:11)、[results/saed2a_initial_state/DECISION.json:146](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed2a_initial_state/DECISION.json:146)、[results/saed3r_h1d0_parammatch_multiseed/SAED3R_H1D0_PARAMETER_MATCHED_DECISION.json:18](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed3r_h1d0_parammatch_multiseed/SAED3R_H1D0_PARAMETER_MATCHED_DECISION.json:18)、[results/saed4_horizon_fusion/SAED4_DECISION.json:35](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed4_horizon_fusion/SAED4_DECISION.json:35)、[results/saed4r_baseline_preserving_fusion/SAED4R_DECISION.json:39](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/saed4r_baseline_preserving_fusion/SAED4R_DECISION.json:39)。

## 5. 跨电池信息：混合改善不等于正确检索有效

N45 fixed Top5/temp0.1/alpha0.25：A2对同权重M4均值+0.172983pp，3/4域正，却只2/4胜错配value、2/4胜source均值；ISU/MATR/Stanford覆盖均未达source-derived阈值。共同支持下控制失败仍在。MATR短段变差；Stanford长段仅7块，Tongji长段无目标，不能宣称长期普遍改善。

**N45 key仅用SOH100、SOH100−前5均值、SOH线性趋势的source标准化距离，加SOH曲线Pearson；RAW只用于identity fingerprint去重，不参与相似度。** 这是与可能学习RAW相对表示的BatLiNet候选的重要区别；N45失败不否定全部RAW差分/learned-key机制。同时，源真实future为训练bank，不是待预测电池推理可见信息。

来源：[scripts/n45_retrieval.py:40](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/scripts/n45_retrieval.py:40)、[scripts/n45_retrieval.py:68](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/scripts/n45_retrieval.py:68)、[results/n45/GATE_A_DECISION.json:3](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n45/GATE_A_DECISION.json:3)、[results/n45/ALL_PAIRED_GAIN.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n45/ALL_PAIRED_GAIN.csv:1)、[results/n45/COVERAGE_GATE.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/results/n45/COVERAGE_GATE.csv:1)。

源验证key相似–future误差负相关，在inner接近0或转正，只提示固定key对应未稳定转移，不构成域移位因果结论。Gate B Adapter未训练，不是已有正结果；不能借文献模块替换名字后省略真实/错配/均值控制。

## 6. 观测支持残差与未来脱节

N46 P_FULL对B0+0.183912pp，但B1额外辅助训练本身已+0.181960pp；P_FULL额外仅+0.001952pp。P_ISO四域都更好，正确/错配响应差仅约0.000810pp。四域解析support拟合MSE都下降，却未转成实用future增量；未缩放解析fit也不等于乘gamma后的实际部署修正。

来源：[report/n46/SCREEN_GATE_COMPARISONS.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/n46/SCREEN_GATE_COMPARISONS.csv:1)、[report/n46/N46_FINDINGS_AND_DECISION.md:58](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/n46/N46_FINDINGS_AND_DECISION.md:58)。这支持“支持拟合成功不足以保证未来修正”的当前失败模式；不能由此判所有函数适配无效，也不能继续堆adapter掩盖缺少迁移假设。N46 STOP_PRIMARY、N46 C/N47未开；仅保留辅助训练的有限方向性信号。

## 7. SMHT与Mamba：可解释结构不等于必要机制

SMHT40/40从头训练的每电池风险已重算。H0比F_DENSE平均+0.018746pp，只有4/8task-seed、2/4domain、1/2seed正，CI[-0.116674,0.158520]pp跨0。**H0微小均值不是稳定收益，不改名主候选。** H_FULL比F_QUERY−0.013133pp、两个seed都非正；比F_DENSE−0.001817pp，比H0−0.020563pp。低支持细节能量减少约79.8%，不是预测机制成功。full128可逆层次与flat128函数空间相同，AdamW/weightdecay坐标不等价，不是新增表达能力；S1未开，组合失败不能归因单项。

来源：[report/smht/S0_EFFECT_SUMMARY.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/smht/S0_EFFECT_SUMMARY.csv:1)、[report/smht/S0_DECISION.json:3](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/smht/S0_DECISION.json:3)、[report/smht/S0_BEHAVIOR_SUMMARY.csv:1](D:/develop/patchtst/battery_ai/_smht_support_matched_worktree/report/smht/S0_BEHAVIOR_SUMMARY.csv:1)。

M8三折源内OOF：Mamba对参数匹配CNN均值+0.043402pp，仅2/3fold、2/3seed正；最坏source域损害0.127493pp，long horizon CNN反而好0.047403pp。连续carry对Reset仅+0.010440pp、4/9对正，均NO_GO。**简单局部网复现了大部分总体表现，SSM carry必要性未建立。** M8列名outer的0/1/2是源内OOF折，不是最终outer test。BatteryMFormer matched adapter7.5002%只约束该K100/零condition/anchor适配路径，不能否定其原生训练模型。来源：[results/m8_cross_architecture/MECHANISM_GATES.json:56](D:/develop/patchtst/battery_ai/_m8_cross_architecture_worktree/results/m8_cross_architecture/MECHANISM_GATES.json:56)、[results/m8_cross_architecture/PAIRED_EFFECTS.csv:1](D:/develop/patchtst/battery_ai/_m8_cross_architecture_worktree/results/m8_cross_architecture/PAIRED_EFFECTS.csv:1)。

## 8. 对D阶段的约束

| 目标 | 已有证据 | 证据空白 | 当前处理 |
|---|---|---|---|
| SOH-only/direct强下限 | N43/N46/SMHT真实结果 | 新候选必须在共同协议上匹配 | 固定最低基线，不包装新模块 |
| 同条件下RAW对应是否提供SOH外增量 | N36单delta、N43 SNL局部信号 | phase/单位/坐标、共同条件支持；强SOH+condition/condition-only/正确-错配-null闭环 | **至多一个有条件候选草图；未满足前提则0候选，不启动大矩阵** |
| 相似SOH未来检索 | N45平均改善但control与覆盖失败 | 正确value稳定胜均值/错配，可信支持；learned RAW key尚未测试 | 当前不设计更大memory/adapter，不由BatLiNet精读替代本地证据 |
| 观测残差外推 | N46净差/特异性失败 | 能被反驳的支持到未来迁移假设 | 不重开N46 C，不新造N47矩阵 |
| SSM/动态gate必要性 | M8与SAED匹配净差不稳 | 强局部网之外稳定增量 | 局部CNN做强对照，不增造SSM模块 |
| 层次/支持正则长尾增益 | H0不稳，H_FULL STOP | 已预注册且成功的单项必要性证据 | 保留负结果，不挑H0补救，不自动S1 |

仅B证据不能保证任何新网络具有创新性或收益。适合评审的草图只能承载明确的“同条件RAW增量”可证伪问题，而非已经获准开训的新方向。A的数据合同与C的原论文/官方代码若不能补足迁移假设，应允许D为“证据不足，0候选”，不要为满足数量凑大adapter。

## 9. 对唯一条件候选的具体复核

拟评审：先修复因果前缀合同，再按charge/discharge两个既有slot段分别编码RAW，与SOH主干结合；只在source-train以同SOH/同真实条件电池对的未来差异作辅助监督。**这不是本次已训练网络，也未判为GO。**

| 与旧路线比较 | 可成立的实质差别 | 仍不足以构成新机制的部分 |
|---|---|---|
| N36 delta-only | 从自身first5参考的圈间差，改为source训练电池之间的监督关系 | 单纯再加delta encoder或pair头仍可能只是参数化变化 |
| N43 fixed OT | 成对监督可以训练RAW表示，而不是固定摘要/OT后拟合探针 | fixed OT失败不证明学习关系会成功，须保持强SOH/condition对照 |
| SAED自身/global参考 | reference依赖改为跨电池source训练对；推理不需其他电池 | 局部RAW编码本身已有先例；不能称charge/discharge slot分组为物理SOC对齐 |
| N45 SOH-key检索 | source future仅作训练loss；推理不调用donor未来或memory bank | 若推理仍按SOH检索并混合future，就退回已失败Gate A范式 |

第四通道是合成采样index，**300点拆成charge/discharge各150个slot只能叫阶段slot分组，不能叫同电压、物理SOC或真实时间对齐**。必须由A追溯每段实际生成路径；未通过严格前100圈因果重建时，候选保持BLOCKED，不能拿旧cache继续训练验证因果前缀。

若成对loss为 Σ w_ij ||(预测_i−预测_j)−(标签_i−标签_j)||²，设r_i=预测_i−标签_i，则它就是Σ w_ij||r_i−r_j||²，即预测残差的图Laplacian二次型。它重加权/耦合既有source标签，**不增加推理信息、不提供额外独立样本、不自动获得可辨识性**；可能仅产生群体均值收缩/误差相关惩罚。因此必须比较：

- 同SOH/同真实条件的正确pairs，对等degree的随机/错配pairs；pair只按合法前缀和可观测条件定义，不按future差选对。
- 同一pair loss用于强SOH-only及SOH+condition预测器，隔离普通监督重加权；另保留condition-only，避免RAW只识别材料/协议。
- RAW同容量无pair版本与正确RAW、null/同条件错配RAW；继承相同预算、选模、anchor及pair/horizon mask交集规则。不同图不要求逐元素相同mask，应报告有效边数、有效degree和支持差异，不得按future mask重接边。
- pair未来标签和mask仅来自source-train；目标电池future、全体寿命、未来mask不能参与pair、归一化或推理。条件缺失不以dataset名称伪造温度/倍率。

只有先解释原论文何种关系能从支持延伸到未来，再证明真实对应优于这些控制，才可能谈关系机制；目前只允许具体评审，不能由文献和旧局部信号直接授权新训练矩阵。

## 10. 优势、风险与置信度

优势：保留正反证与全部关键控制；从每电池风险重算N33全部24单元、N36全部24单元、N43全部512主单元、N46全部52个可用神经单元和SMHT全部40单元；M8四个contrast的九配对均值也复核。213个初始输入再补3个code/manifest，合计216个SHA；1329项数值检查通过。检查数含重复cohort一致性校验，不是1329个独立科学试验。

风险：开发域反复暴露、任务与电池重叠、source-val选模乐观、有限seed和预算、RAW物理轴不可验证、源/目标条件支持不足、mask非随机删失。不同horizon有效电池集合变化不能直接解释为纯时距机制；零支持写NA，不是0误差。

**置信度：执行状态与数值为高；“当前协议未确立稳定独立机制”为中；未知域普适性、电化学因果、RAW零条件信息不作结论。**

## 拓展思考

额外信息可能存在，与当前表示已能稳定跨域利用，是两件事。前者有局部反例，后者缺少控制闭环。数据和条件支持应先决定问题，再决定网络。

## 你可能想知道

当前材料足以建立最低对照与停止边界，尚不足独立支持新论文模型。已有负控制改变了可主张内容；C阶段模块迁移必须对应明确被证据支持的问题，而非只增加结构。
