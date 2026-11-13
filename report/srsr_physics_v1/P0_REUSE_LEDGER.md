# P0 证据复用登记

本表登记本轮实际复用和新增核验的范围。逐文件旧报告SHA及读取范围见同目录的P0_PHYSICS_READINESS.json与P0_REUSE_AND_GAPS.md。

| 证据 | 状态 | 实际核验 | 剩余缺口 |
| --- | --- | --- | --- |
| 固定576电池、十域成员和LODO角色 | REUSED_VERIFIED | 身份清单与实际缓存匹配，四个nested开发任务的12份train/val/inner身份SHA重新核对 | 历史开发曝光继续披露 |
| 原前100保留记录VIQ及mask | REUSED_VERIFIED | 576份trace白名单数组与当前输入逐位一致 | 上游静态容量阈值phase筛选依赖继续披露 |
| 原始供应PKL到当前prefix生产链 | REUSED_VERIFIED_FOR_BOUNDED_SUBSET | 预先固定23块，原VIQ、mask、时间网格、插值索引和权重重建一致 | 其余553块原始文件未重新解码，仅保留历史SHA及当前size/mtime核对 |
| 当前FP32和旧canonical版本差异 | NEEDS_REFRESH_FOR_OLD_NUMBERS | 已明确旧float16四通道和当前FP32双相位VIQ的不同身份 | 旧输入上获得的探针数值不能直接移植 |
| 前100物理循环、形成圈和RPT合同 | BLOCKED | 复读既有编号审计与严格合同延期报告 | 70块截断差异及MATR原计数偏移未形成全队列严格合同，旧16次严格训练仍为0 |
| 真实时间、SOC与电化学状态标签 | BLOCKED | 追溯处理后时间修接、长gap压缩和原始有限样本 | 真实老化时轴、SOC、SEI、LLI、LAM独立真值未认证 |
| 温度观测 | NEEDS_REFRESH | 原始23块中6块存在、17块缺失 | 553块保持未知，未拟合温度填补或输入网络 |
| 新48维VIQ代理 | NEW_VERIFIED | 明确单位、mask、源训练统计、缺失规则和cutoff隔离，39模型/种子工程验收 | 确定性重表达的预测增益与物理解释须由P1–P3分别回答 |
| 历史30个R0训练与source-selected权重 | REUSED_VERIFIED_WITH_PROVENANCE_GAP | 30份source GPU预测精确重放，1140项训练合同字段核对，初始化和scaler匹配 | 20份扩展种子原锁字节未找回，依靠历史锁链与逐项合同重建，详情见R0_TRAINING_PROTOCOL_AUDIT.json |
| 旧物理特征负结果与Flow可辨识性审阅 | REVIEWED_AVAILABLE | 逐条保留N33/N34/N37及旧Flow报告的适用范围和反例 | 本轮未重跑旧标签探针、旧SOH输入模型或全部附录 |

P0标签数组解码为0。有限原始审计完整反序列化了23个pickle容器，未来容器内容曾临时进入内存，计算与导出只使用允许前缀。文件完整性扫描与标签解码的访问口径分别登记。

结果门控依用户授权只作科学判定记录。物理语义与数据可用性限制继续决定能够使用的变量与能够书写的Claim。P3采用有效记录坐标，当前证据支持的状态解释范围见P3_DYNAMICS.md。
