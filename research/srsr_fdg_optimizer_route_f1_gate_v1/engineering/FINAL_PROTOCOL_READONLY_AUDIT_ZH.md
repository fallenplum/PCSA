# 本轮源域协议与执行身份只读审计

审计日期为2026-11-13。对象为已同步到本地的冻结源码、54份source proxy回执、36份formal回执、source选模封存及72份source-forward复算回执。

**本次核验范围内，未发现改变科学比较的身份、选模绑定或登记训练预算缺口。**置信度评级为高，依据为逐项哈希、完整矩阵和跨文件数值一致性检查。私有原始checkpoint及数据工件的本地逐字节复验仍待最终归档执行。

本次没有SSH，没有访问target数组，没有模型前向、反向或优化器更新。唯一新增文件为本审计记录。审计时本地同步快照尚未包含`FINAL_RESULTS.json`。

## 1. 冻结代码与登记身份

| 对象 | 本次实际核验 |
|---|---|
| 科学锁 | SHA256为`e6683e1dfd2ff661a999cf93544f6fce5e95dcecf7777fb3b0715134a6c62551` |
| 锁内科学源码 | `private/PUBLIC_SOURCE_REPLAY`中204/204个文件逐字节SHA命中锁 |
| 本任务直接维护的科学源码 | `scripts`中13/13个Python文件SHA命中锁内对应部署路径 |
| 固定规格 | 当前`SPEC.json`原字节SHA命中锁 |
| 工程验收 | 当前`ENGINEERING_ACCEPTANCE.json`原字节SHA命中锁 |
| 登记后处理driver | 三个当前私有driver分别命中`POST_TRAINING_DRIVER_SPEC.json`与`POST_TRAINING_DRIVER_AUTHENTICATION.json` |
| source分析封存 | `SOURCE_SELECTIONS_SEALED.json`登记的所有source分析文件SHA逐一匹配 |

三个后处理driver的实际SHA如下。

```text
evaluate_completed.py
b16d0ae6cb40e31fdf6c5b5d740cf32f266fb7e09d337f6e8d6fe95c75a3eb41

finish_registered_round.py
4666a1d1a321ea1d94a17c6ad631f0493ba17da02bfb6d589428d3ab500f6eb2

source_mechanism_runner.py
5359d9c22808c548ec58db3d5130bf890215fbfc5470e5f67bf9b03f3460eb92
```

锁内64个数据、初始化及验收工件中，本地直接存在并重新哈希的为2个公开文件。其余62个私有工件保留在服务器。本次能够核对它们的冻结SHA、source上下文身份和登记driver在source复算时执行的身份检查。最终私有归档仍须对64个实际工件逐字节哈希。当前204个源码副本的哈希核验也应与该归档的服务器实际文件检查并列保存。

## 2. 训练矩阵与初始化

| 阶段 | 实际完整回执数 | 固定角色 |
|---|---:|---|
| tune | 36 | seed2024有限source超参数候选 |
| confirm_proxy | 18 | seed3407复用seed2024的超参数，在自身proxy选择轮次 |
| formal | 36 | 三折、两种子、六模型单元完整重拟合 |
| 合计 | 90 | 全部回执为`COMPLETE` |

三折为UL_PUR、RWTH、ISU_ILCC。正式矩阵包含SR-111的CENT_SGD、CENT_ADAM0、FEDAVG、FEDADAM，以及SR-000的CENT_SGD、FEDAVG。全部正式身份唯一且覆盖完整。

90份回执的`target_labels_read`均为0，`lock_sha256`均命中同一冻结锁。每个单元均完成200轮。proxy含5个训练客户端，formal含9个训练客户端。逐单元的客户端权重与各自source-train电池数占比一致。

54个seed2024单元及36个seed3407单元均核对到对应初态SHA和原PM16归档SHA。全部模型记录100,525个参数，16维状态，VIQ-only部署输入身份，以及匹配的SR-000或SR-111路由身份。

| Seed | 原PM16归档SHA256 | 初态SHA256 |
|---|---|---|
| 2024 | `fa612c573b3453ca088f577b482afe5a9f01b42ee265bf5c5889d2bbc30b9dda` | `39a35f4162fe139688345dbf02c7823a4d837d4ad5cb488280e2827fd0fc5084` |
| 3407 | `1712e2eadcae2bbae80c31fc168313f00a0fa0ed61ef18fc46b8f522a53665e3` | `a2a5f44e214a7353b60859402002b0e0ddbcae630dac8f06ea727c792352bb39` |

### 元数据解释事项

90份回执仍含旧builder继承的`canonical_initializer_restored=false`字段。当前冻结`common.build`会在旧builder构造后加载认证原PM16归档并断言参数初态SHA，随后写入`initializer_registry=original_two_seed_base_archives`及原PM16归档、初态SHA。本次90份回执的这些认证字段全部一致。

最终报告应交代这个继承字段的历史含义，同时使用本轮认证registry和双SHA说明实际学习起点。保留现存回执原字节及其封存哈希。

## 3. source选模与双轨checkpoint绑定

已对`PRIMARY_SOURCE_CHOICES.json`中的36组formal/proxy关系逐一核验。

- formal单元集合、choices登记集合和source seal登记集合完全一致，36份formal回执SHA逐一相等。
- 每份formal回执的`source_proxy_unit`及`source_proxy_receipt_sha256`均指向正确的已完成proxy。
- formal的`selected_round`和`best_round`等于对应proxy的`best_round`，取值均在1至200之间。
- 对应proxy与formal的fold、seed、模型、优化器、客户端学习率、服务器学习率及mu一致。
- 每份formal均保留`secondary_seen_validation_selection`，其目标域选模标志为false。

当前完整choices和formal回执确认的source超参数如下。

| Fold | 共同SGD学习率 | CENT_ADAM0学习率 | FedAdam服务器学习率 |
|---|---:|---:|---:|
| UL_PUR | 0.01 | 0.0001 | 0.1 |
| RWTH | 0.01 | 0.0001 | 0.1 |
| ISU_ILCC | 0.01 | 0.0001 | 0.01 |

主轨使用proxy轮次迁移选取的`selected.pt`。次轨使用源训练来源内部validation选择的`seen_validation_selected.pt`。36个单元中，两轨选中轮次均不同，因而必须持续保留两轨的独立身份与评价。原始checkpoint在服务器，当前已登记并完成的source-forward复算提供了两轨实际checkpoint认证证据。

## 4. 72个source-forward复算与封存

`SOURCE_FORWARD_REPLAYS_SEALED.json`登记的72个单元覆盖36个formal模型与两条固定track，集合完整且没有重复。72份source复算回执的原字节SHA逐一命中forward seal。

对每个复算单元已核验以下内容。

- `role=source`，状态为`SOURCE_REPLAY_COMPLETE`，`exact_source_forward_replay=true`。
- checkpoint文件名、SHA及轮次与对应formal回执的固定track一致。
- fold、seed、模型和优化器身份与formal回执一致。
- source输入归档SHA指向该fold冻结full-context的`val.npz`。
- `metrics.full.point_MAPE`与对应track保存的source选模分数精确相等。
- `independent_array_max_abs_difference`与`serialized_array_max_abs_difference`全部为0。
- 72份回执的分析代码SHA与登记评价driver一致。

冻结评价driver在实际source replay前会重新校验完整科学锁、36份formal/proxy绑定、两轨checkpoint及原validation归档SHA。每次source前向后还会逐数组比对原保存的query预测与anchor，并核对监督身份。这些步骤已经由本次认证的driver源码和72份成功回执共同支持。

```text
SOURCE_SELECTIONS_SEALED.json
8c09e31b05f33cdacffb1af38408f6a8680b3a0b0ade5b45124bf45b9d72cb33

SOURCE_FORWARD_REPLAYS_SEALED.json
6ae82318535a4a65c711317a1159c0fc7108b3cf9ced7d8431186e2200dd5271
```

最后一份source replay完成于`2026-11-13T11:08:40.672606+00:00`，source-forward seal完成于`2026-11-13T11:08:40.676486+00:00`，顺序一致。其封存状态为`ALL72_SOURCE_TRACK_REPLAYS_COMPLETE_BEFORE_NEW_TARGET_ACCESS`。

## 5. 登记训练预算核对

逐单元按200轮、每轮20个本地步、有效batch32和固定客户端数重新计算，全部与各自回执一致。

| 阶段 | 模型数 | optimizer更新 | 客户端梯度batch | 样本访问 | server更新 |
|---|---:|---:|---:|---:|---:|
| tune | 36 | 432,000 | 720,000 | 23,040,000 | 3,600 |
| confirm_proxy | 18 | 216,000 | 360,000 | 11,520,000 | 1,800 |
| formal | 36 | 720,000 | 1,296,000 | 41,472,000 | 3,600 |
| 合计 | 90 | **1,368,000** | **2,376,000** | **76,032,000** | **9,000** |

三个主要累计预算恰等于固定SPEC对应的登记上限。集中式更新数与联邦本地更新数保留各自定义，梯度batch和样本访问另外对齐。12个fold/seed/context组内，所有候选模型的样本访问、合法标签消费和客户端电池数一致。

登记回执累计合法标签访问如下。

| 标签角色 | 实际累计访问 |
|---|---:|
| main query | 1,215,437,832 |
| main anchor | 75,433,998 |
| auxiliary query | 1,215,437,832 |
| auxiliary anchor | 75,351,300 |

这些数字表示含重复抽样的训练访问次数。query与anchor的有效支持不同，不能用电池数或样本访问数替代合法标签分母。

所有集中式单元的逻辑模型通信量为0。联邦单元按100,525个FP32参数、完整客户端参与和200轮计算，与每份回执一致。累计模型下载23,884,740,000字节，模型上传23,884,740,000字节，控制变量通信0字节。该字段保留模拟联邦参数载荷定义，实际传输协议开销另待工程成本报告。

## 6. source机制诊断与条件式generic计数

已登记的source机制诊断完成12个参数点，实际执行432个effective-batch梯度计算、1,728个microbatch反向、13,824次source电池访问。记录optimizer更新0、失败诊断尝试0、target读取0。诊断访问应在最终成本表单列，避免遗漏附加计算。

`GENERIC_TRIGGER.json`状态为`SOURCE_GENERIC_TRIGGER_NOT_MET`。额外FedProx/SCAFFOLD控制未触发，`GENERIC_CONTROL_SUMMARY.json`中的registered、completed、optimizer更新、梯度batch、样本访问和target评价计数均为0。source seal中的`generic_models=0`与这些记录一致。

`F1_FINAL_SOURCE_GATE.json`记录`F1_admission=false`，source收敛登记条件为已核验且无未解决项。现有计数与冻结条件式流程一致，未见额外选择聚合模型训练记录。本次只核对已有F1结果文件的来源、哈希与计数，没有重跑机制诊断。

## 7. 剩余验收范围与风险

### 已核验材料的优势

- 完整90模型训练回执与36模型正式矩阵能够逐单元重建，登记预算可以精确加总。
- 主次两条source选模路径均具备checkpoint绑定和72份精确前向复算证据。
- 科学源码、source选模、机制分析和评价driver形成可查验的SHA链，条件式generic数量与登记流程一致。

### 当前核验的限制

- 私有源数组、初始化权重及训练checkpoint主要保存在服务器。本地本次核验使用认证回执和锁定SHA，最终归档仍需验证实际文件。
- 90份`COMPLETE`回执证明90个单元完成。实际失败尝试、部分执行消费、worker启动退出墙钟与SIGSTOP维护区间须由canonical控制器及IO journal继续对齐，当前不填入推测值。
- 历史`canonical_initializer_restored`字段可能引起误读，最终报告应补充本轮认证初始化的加载与哈希依据。
- 本轮source proxy上下文共享若干来源，条件区间及F1筛查仍需保留上下文依赖和历史研发曝光的限制。
- target评价完成状态、target数组复算、最终成本对齐、最终归档与推送由后续真实完成记录验收。

**本次只读审计没有发现需要改动科学代码、重训已完成单元或重新选择checkpoint的依据。**下一项工程验收应继续使用已冻结的driver完成目标队列，并在真实完成后运行成本对齐及私有归档核验。
