# 本电池早期参考的source整域留出预测资格

2026-10-23，真实标签解码和本阶段预测器拟合之前登记。沿用已完成的reference_context_qualification_v1 32折输入，不重新清洗、重生标签、换split/scaler或追加信息。此阶段不是新网络论文验证，也不撤回C RAW、observer、HCLD的STOP。

## 问题与信息合同

检验：给定同电池容量历史H100与观测支持M210，早期参考R90能否在本折未参加拟合、归一化及选模的source域上提供预测增量。32折来自四个原任务各8域；各折fit、selection、held精确复用已发布输入资格角色。Tongji、CALCE5、UL_PUR2保留；域不是已认证化学体系/温度/策略。旧训练、验证及inner聚合报告暴露完整保留，不把角色重分配称为抹去历史曝光。

输入仅同电池前100提供记录的VIQ、容量史及既有支持摘要。管理ID/域仅用于角色、配对、汇总，不进forward。C-v1是提供运行容量代理，非统一RPT健康、不可逆损失或EOL；未来未知操作没有被补全。各折scaler与keep已经仅以fit拟合，此阶段不再拟合输入统计。

真实source目标来自已登记source_target.npz，仅白名单解码target[5000] FP32和mask[5000] bool；容量索引、提供cycle/time、未来长度等其他成员不解码/入特征。不重读原pickle或重新生成目标。prefix容量编码与target历史段因原计算顺序可能非逐位相等，不以标签重建anchor。anchor仍为本电池输入soh_encoded[99]；监督及评分排除[:100]。

所有source电池可能在其他折作fit/selection，不能声称阶段从未解码任何held电池标签。每个预测器的数据接口只接本折fit/selection标签；held输入无目标。训练统一完成前，不计算本折held风险或读取held评分文件。

## 模型与完整预算

|臂|输入及结构|目的|
|---|---|---|
|H|400槽，只有H前100槽及fit-keep列有效，其余置零；原MLP build_model(400,seed)|与HM/HMR相同参数图的信息控制|
|H_STRONG|原强SOH-only build_model(100,seed)，H100；宽335，约93k实际计算参数|避免以收窄的H400代表最强SOH-only|
|HM|同H400完整结构，开放前310槽且仅fit-keep有效|给定观测支持的控制|
|HMR|同H400完整结构，开放前400槽且仅fit-keep有效|静态参考候选|
|RIDGE|H100，原锚定128节点Ridge；每折仅以selection选择固定5值alpha|强直接函数SOH-only参考|

H/HM/HMR均宽145、93345总参数，同fold/seed结构及所有初值完全相同。禁用槽和fit近常数列对三组都严格置零；100维H_STRONG/RIDGE也将fit-keep为false的H列置零（已核32折H均保留100列）。有效活跃权重及优化条件仍可能不同，不能称纯信息量或相同有效容量。H_STRONG宽335、93355参数，与三组只保证原共同预测头同初值；不声称其extractor相同。所有臂使用相同电池、anchor、128query目标及mask。

**固定256个神经拟合：32折×4臂×seed42/3407。固定160个Ridge拟合：32折×5alpha (1e-4,1e-2,1,100,1e4)。总416正式模型拟合。** 每个Ridge拟合含128个固定监督节点的闭式子目标，报告实际支持节点数；不是只报告选中32个而隐藏160个拟合。没有额外神经搜索、baseline或救援实验。

执行清单288单元：每折依seed42/3407各H/H_STRONG/HM/HMR八单元，随后一个包含五值拟合的RIDGE_GRID单元。每折Ridge按非held的selection全程MAE选择；alpha升序、严格改善，精确平局保留较小值，选中系数复用、不再refit。这样不沿用曾基于旧全源验证选过的task-alpha。旧超参数设计/开发暴露仍不消除。

训练：原C AdamW lr3e-4、wd1e-4、batch32、FP32 CPU每进程1线程、128query支持内encoded MSE、clip1、max40epoch、patience10；每epoch仅selection等域等电池真实容量单位全程MAE严格下降选checkpoint。无辅助loss、单调约束、horizon加权或修正头。同fold/seed各神经臂使用同torch randperm、相同query监督；提前停止可不同，报告共有epoch顺序。Ridge无seed，不复制为两个独立样本。

调试仅合成工程测试，**真实数据调试及合成/调试optimizer更新均0**。工程测试可有合成forward/backward以核梯度和mask，不是模型训练。正式单元独占CLAIM、无自动fit重试；中断/失败保留计数和权重。全部计划拟合均完成才评分，不按局部表现缩预算或扩矩阵。

## 资源、发布和完整屏障

采用最多4个独立CPU子进程，每个torch/BLAS线程1、num_workers0，无GPU/DataLoader worker。启动前记录逻辑CPU和可用内存；可用物理内存至少6GiB方可4并发，否则降到2/1，仅改变调度，不改变种子/数值合同。源码/输入/目标身份、结构初值、完整清单、合成验收及本协议先冻结推PCSA并核远端SHA；本地发布回执存在才允许prepare目标。prepare仅生成fit/selection标签产品，无held标签产品，保存逐文件读取/失败账本；DATA_READY另行推送并核SHA后，以私有发布回执门禁允许训练。

每单元保存selected/last checkpoint、optimizer/RNG、history/顺序/梯度、selection预测标签mask、未评分held全格与query预测、输入scaler身份、恢复一致性和hash。Ridge保存五套系数/支持、五个selection风险和选中身份。每单元完成后，由串行父调度器推匿名执行/训练回执及状态并核远端；子训练进程不执行Git。推送失败停止提交新训练，已在途单元允许完成并保存，不重跑拟合或换通道绕过。

**评分屏障**：288单元/416拟合全部完成且选中held预测完整后，保存SOURCE_COMPLETION与每个预测SHA，推送并核远端。其后单次统一打开本折held目标评分，不能边看held边修改剩余模型。held预测在屏障前不得包含目标、有效mask或任何风险值。每折held标签已可能在其他折fit暴露，接口隔离不能被夸大为全研究从未接触这些标签。

## 固定指标与聚合

沿用原C真实容量比例MAE主指标、RMSE/MAPE(%)/bias/level-residual MSE及cross-term、负预测比例，原full[100,5000)、near[100,150)、[100,200/300/500)、[500,5000)和tau50/100/200/400。tau是记录偏移99+tau，不是已核实物理循环。评分支持原mask且真实目标>.01，history不评分；无支持保留并报告，不补标签。窗口分解使用全程bias，保留交叉项。

每fold先电池平均，之后每任务8域等权，再四任务等权；神经组同一电池先平均两seed风险，等价的线性风险仍同时报每seed。逐电池改善在同fold/ID先平均两seed，再计算比例，折/任务等权；不是将seed当电池。每域方向先对该域的重复任务及seed风险平均，再计10个独特source域的方向。重复任务、fold和域不构成32独立域，不报告伪独立CI。

预定主比较HMR对HM；辅助HM对H、HMR对H/H_STRONG/RIDGE。H/HM/HMR共享结构仍不能单独排除活跃参数解释；H_STRONG/Ridge用于强整体基线资格，不替代给定HM的条件比较。

## 共同决定晋级的门槛

1. HMR对HM全程等任务/域MAE相对改善至少3%。
2. 两seed各自总体HMR优于HM；至少3/4任务的两seed平均方向正；至少6/10独特source域的重复任务/seed平均方向正。
3. 同电池先seed平均，HMR对HM的全程改善比例按任务/折等权至少.55。
4. HMR全程MAE分别优于H、H_STRONG及selected H-Ridge。
5. HMR的near[100,150) MAE相对HM、H_STRONG、selected H-Ridge各不超过5%恶化；必须有配对有效支持，不以tau单点替代窗口。
6. 登记任务、seed、ID/监督支持、预测/工件身份、正式次数及恢复一致性完整。必要支持缺失、失败/未完成不得视为通过。

全部通过为PASS_STATIC_REFERENCE_TRANSFER：仅支持本表示/函数类在历史已暴露source内部的整域留出资格，可进入问题针对性结构论证；仍不证明个体物理退化、因果、最终outer或CCF创新。否则STOP_STATIC_REFERENCE_TRANSFER，分别解释“条件增量不足”和“整体/近端风险不足”，不能由后一类失败反推RAW无信息。保留全部域/种子/电池比例及最坏风险，不挑最好域/指标。

优势是用真实折内统计、同图控制和强H基线直接检验目前的迁移证据缺口。风险是历史开发暴露、粗来源域、2/5块小域、标签代理及有效容量/优化差异；即使过关，也未完全分开组条件代理和个体状态线索。工程合同置信度需验收后认定，R跨域作用及新网络必要性在执行前未知。

完成后本轮停止：不追加seed、loss、联合微调、D修复、outer、Na/Zn或新的高阶模块。本地保留完整私有制品；远端仅共享代码/配置/测试/匿名计数、聚合结果和hash，无RAW、ID明细、标签、权重、scaler值、凭证或私人绝对路径。下一步设计只能针对本轮观察到的具体限制，不能以模型名字代替创新。
