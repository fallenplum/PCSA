# 锁外训练后驱动的独立只读审阅

## 范围与结论

本次读取当前任务SPEC、三个已登记驱动、锁内梯度诊断和训练目标实现。没有读取新target、连接SSH、执行模型或梯度、修改代码或更改门槛。审阅确认的是实现与登记协议的一致性，真实完成情况仍由后续回执和数组复算确认。

F1条件、重叠source关联、四格符号和条件bootstrap实现与本轮登记一致。当前发现的实质缺口集中在最终成本汇总的覆盖范围，见下文。它不改变训练、选模、预测或指标公式，必要时可在最终另做成本对齐，保留冻结driver原字节。

| 已读取工件 | SHA256 |
| --- | --- |
| source_mechanism_runner.py | 5359d9c22808c548ec58db3d5130bf890215fbfc5470e5f67bf9b03f3460eb92 |
| finish_registered_round.py | 4666a1d1a321ea1d94a17c6ad631f0493ba17da02bfb6d589428d3ab500f6eb2 |
| evaluate_completed.py | b16d0ae6cb40e31fdf6c5b5d740cf32f266fb7e09d337f6e8d6fe95c75a3eb41 |
| scripts/diagnostics.py | 30df3be85a3163961e97cb13d5074bf2b91a54b6e5cd7700a9711054709bed02 |
| scripts/train.py | d4261fb4abf0785a04daa636e34c6cf02e046dcbfe63e6183c3bbeb745ece5cc |
| SPEC.json | 2c4894f5135a4c92d8260f851f2b86432ee635e54382c9425a1324647966af01 |
| POST_TRAINING_DRIVER_SPEC.json | 04df8a063861f4eb9d32f3eef219074c1cbeaa06c907b3ab49fb5601dfe87ce8 |

## F1与source证据链

主强基线差距采用同一fold、seed的四source等权风险

\[
\min(R_{FedAvg},R_{FedAdam})-\min(R_{CENT\_SGD},R_{CENT\_ADAM0}).
\]

模块特征在FedAvg的source-proxy selected参数点计算。每个模拟未见source的Selection梯度与五个训练client的加权平均梯度比较，再减去20个匹配随机组的平均affinity。训练client与模拟未见source的梯度处于同一参数点，辅助前缀固定K40，dropout关闭。

四批采样的域均值超额先形成四个batch值，其样本SD用于噪声门。没有把20个随机布局或重叠outer上下文作为新的独立训练种子。

F1实现要求以下条件在相同至少2/3fold中联合成立，并在2024和3407重复。

- 强联邦差距至少0.2个百分点。
- Selection正向超额严格大于0.05，并大于两倍四批超额SD。
- 每seed四source关联rho不高于−0.5，全部删一source相关为负。
- 匹配FedProx和SCAFFOLD仍各留至少0.2个百分点差距。

通用对照仅由source条件触发，最大18模型，无对应target调参。原pre-generic表的两种control字段明确为缺失，原表保留。finisher将实际source-selected generic风险减去原强集中风险，另存post-generic记录后重算同一门。

集中AdamW零衰减的proxy若best_round大于160，且181–200轮相对前180轮的最佳风险出现至少0.02个百分点新改善，convergence_unresolved为真并否决F1。实现没有根据target成绩延长训练。

梯度零范数导致affinity缺失时，原24条关联记录及六条fold-seed记录保留None。关联与F1只消费有定义的特征，缺失计数单独报告。缺少足够支持会返回F1未满足。该决定不阻断既定target评价。

## 重叠source的关联口径

每seed先按pseudo_unseen_source平均三个重叠outer-fold上下文。特征完整时，24条原记录折叠为八条seed-source记录；缺失时仍保留全部原记录，并报告实际可计算数。随后每seed独立对有支持的source计算Spearman和删一source相关，F1关联门仍要求四个source。原始上下文和折叠数量均保留。

该过程降低重复计数，训练池和验证来源的依赖仍然存在。代码明确保留dependent-context说明，不提供关联p值。四个source同时参与proxy模型和轮次选择，因此相关只能支撑当前source选择环境中的观察性机制筛查。

## 四格符号

代码的主要交互为

\[
I=(R_{FedAvg000}-R_{CENTSGD000})-(R_{FedAvg111}-R_{CENTSGD111}).
\]

它也等于

\[
I=(R_{FedAvg000}-R_{FedAvg111})-(R_{CENTSGD000}-R_{CENTSGD111}).
\]

正值表示SRSR的收益在联邦训练下更大，或者联邦化效应对SRSR更有利。解释时仍需并列两种架构各自的集中与联邦风险，避免仅凭交互正值就声称所有来源存在联邦损失。

其余符号与登记一致。

| 比较 | 正值含义 |
| --- | --- |
| CENTSGD111 − CENTADAM111 | 自适应集中优化风险较低 |
| FedAvg111 − CENTSGD111 | 联邦化风险较高 |
| FedAvg111 − FedAdam111 | 自适应联邦优化风险较低 |
| FedAvg000 − FedAvg111 | 联邦环境中的路由收益 |
| CENTSGD000 − CENTSGD111 | 集中环境中的路由收益 |

逐电池improved fraction对federation_cost取负contrast，对其余收益对比取正contrast。交互比例另标为positive interaction，避免当作单一模型的逐电池改善率。

## 评分、区间和输出表

同一电池先平均两个已拟合seed的风险，再在固定目标域内按电池配对重采样10,000次，最后对有支持的目标域等权。MAPE差值采用百分点。RMSE先逐电池计算，再作seed和域平均。

95%区间采用0.025与0.975分位数。四项主要比较的Bonferroni条件区间为98.75%，采用0.00625与0.99375分位数。该同时范围限定在primary轨道、full窗口、MAPE四项对比。其他窗口、指标和secondary轨道的区间已标为描述性。区间没有覆盖完整训练随机性、历史搜索和新来源抽样。

实现包含下列输出。

| 类别 | 当前代码的输出覆盖 |
| --- | --- |
| source机制 | 12个参数点、四批、20随机布局、范数/能量、24条关联原记录，完整支持时八条折叠记录 |
| source模拟未见风险 | 四方法×三fold×两seed×四source，共96行 |
| target逐域逐seed | 六模型配置、两轨道、三fold、两seed和六窗口 |
| target宏平均 | 两seed先平均的域等权与电池等权MAPE、MAE、RMSE，以及逐seed宏结果 |
| 主要比较 | 四项contrast的条件区间、逐域、逐seed及三次删域分析 |
| 路由分解 | 集中路由收益、联邦路由收益及四格交互 |
| 同电池近远端 | near与tail交集、双方支持数、均值及方向冲突比例，保留缺失 |
| 逐电池分量 | 私有风险与预测保存signed bias、level MSE和centered MSE |
| 历史参照 | 旧协议历史AdamW保留身份，列为描述性次级参照 |
| 复算 | 先完成72次exact source前向及评分复算，再允许任一新target加载；target另做独立及序列化数组复算 |

当前程序包含上述交付路径。实际完成及支持数需以未来完整输出验收，不能用静态代码审阅代替。

## 条件性成本完整性缺口

`evaluate_completed.cost_records`仅读取COMPLETE的fits/proxies回执。成功更新、sample presentations和合法标签访问之和覆盖这些完整回执。

如果某个允许失败的超参候选在部分成功更新后退出，且没有COMPLETE回执，其last checkpoint中的已执行更新和样本/标签访问不会加入该汇总。主controller会保留失败attempt，但当前总optimizer_updates字段未将该部分计入。若实际所有任务均成功，该条件不会造成数值缺口。

另外，failed_worker_attempts及recorded_worker_attempts仅来自主`CONTROLLER.json`。若触发了generic，完整generic模型的成本会进入fits/proxies回执汇总，但generic的worker attempt计数来自另一份`GENERIC_CONTROLLER.json`，当前attempt摘要没有合并它。若generic未触发，该条件也不会影响数字。

这属于最终执行成本的覆盖范围问题，当前没有发现由此改变模型、选模或风险评分的路径。最终若出现上述情况，应从两类controller ledger和失败last状态另行生成成本对齐表，明确完整成功回执、小部分失败已执行量、已知下界及未知部分。保留现有冻结driver与原始汇总，在最终报告中并列修订说明即可。

## fit-loop时间范围

`train.snapshot`先累计`now - snapshot_time`，随后执行checkpoint保存，并在保存后重置snapshot_time。因此`elapsed_seconds`排除了每次checkpoint序列化与写盘，也排除了首次计时之前的数据和模型载入。

该字段可描述fit-loop计时，包含相邻snapshot之间的训练和部分验证工作。它无法直接给出端到端worker耗时，也不对应独占GPU时间。

最终可并列报告以下现有记录。

- 完整回执中的fit-loop秒数，明确其排除范围。
- 主及generic controller的started_unix到退出观察时间跨度，注明包含协调器poll延迟。
- 外部运行日志或独立进程墙钟记录，如已有。

多worker时间求和与并行总墙钟需要分别列出。新增卡数或同卡并发会影响观测时间，当前代码没有据此形成模型效率优势的自动结论。

## 优势与局限

优势是source训练、source选择、机制诊断、条件式通用对照和target访问之间存在明确封存顺序。四格符号、配对单位与多重比较范围均可追溯至登记SPEC，负向来源与支持数保留。

局限包括三fold与两个seed、四个重复使用的source模拟未见来源、历史target研发曝光、集中AdamW零衰减与历史强方案的协议差异，以及上述成本覆盖范围。当前结果适合完成本轮有限机制筛查，论文级泛化与因果主张仍需独立证据。

本审阅未新增门槛，也未改变任何冻结实验、运行任务或源目标访问顺序。
