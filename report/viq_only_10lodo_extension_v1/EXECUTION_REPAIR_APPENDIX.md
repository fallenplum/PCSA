# 工程执行与修复成本附录

## 完成范围

共180项成功评价、164份新增source训练回执和16项认证复用。本附录依据JSON回执与私有工程记录统计，主指标沿用冻结报告。

## 推理与评价成本

evaluator耗时为eval_one实测wall，包含恢复、评分与归档IO。source和target推理wall包含输入搬运、完整forward和共享GPU争用。CUDA event区间与进程显存峰值分别列示，其口径覆盖各自事件区间和进程存活张量。

| 模型 | 成功评价 | evaluator秒 | source推理秒 | target推理秒 | source峰值分配GiB | target峰值分配GiB |
| --- | --- | --- | --- | --- | --- | --- |
| SR-111 | 20 | 35.505 | 6.524 | 1.527 | 0.123 | 0.123 |
| Vanilla-Mamba2-Flow | 20 | 32.714 | 6.404 | 1.321 | 0.096 | 0.096 |
| BatteryMFormer-VIQ | 20 | 56.728 | 9.297 | 1.672 | 0.472 | 0.098 |
| IC2ML-VIQ | 20 | 37.670 | 8.084 | 1.508 | 2.286 | 0.364 |
| CPTransformer-VIQ | 20 | 37.355 | 6.164 | 1.546 | 0.159 | 0.080 |
| PatchTST-VIQ | 20 | 36.052 | 6.514 | 0.653 | 0.160 | 0.097 |
| iTransformer-VIQ | 20 | 35.706 | 6.492 | 0.934 | 0.069 | 0.039 |
| CPMLP-VIQ | 20 | 27.157 | 4.461 | 0.580 | 0.036 | 0.023 |
| TimeMixerPP-VIQ | 20 | 538.351 | 220.510 | 242.078 | 0.255 | 0.260 |

## 旧失败与纯评价修复

旧评价保留42个失败单元。旧controller START至FINISH的可观测耗时覆盖42项，合计841.656秒，另有0项耗时未知。该口径含controller轮询延迟，缺失耗时保留UNKNOWN。
纯评价修复实际启动122次，成功122次，失败0次。controller observed wall与evaluator实测wall分开记录。source选择封存的前后字节SHA一致。
原失败日志已保留42份SHA摘要，旧private runtime中42份缺少结束时间。

## 断点恢复与迁移

工程记录包含2次迁移尝试失败和1次source断点恢复。恢复沿用同一正式单元与既定source选择预算。工程尝试事件间隔可与source训练重叠，单独保留其口径。
migration_v1的JSON记录异常类型为MigrationError，preflight至失败事件间隔为280.773秒。
migration_v2的JSON记录异常类型为MigrationError，preflight至失败事件间隔为114.288秒。
已确认暂停事件至恢复进程启动或原进程CONT的事件间隔为959.479秒。该时间是事件口径，精确SIGSTOP至首个forward时长保留UNKNOWN。

## 证据与解释边界

公私有失败、runtime、日志及工程JSON的SHA摘要保存在OPERATIONAL_ACCOUNTING.json。私有路径、完整日志正文与个体记录保留在私有证据中。未写入durable INTENT前的额外物理forward和标签访问保留UNKNOWN_IF_FAILURE_PRECEDED_INTENT。
优势是成功评价与失败工程成本分账、口径和缺失值可追溯。风险是轮询延迟、部分旧runtime缺少结束标记以及暂停事件的观测边界。
