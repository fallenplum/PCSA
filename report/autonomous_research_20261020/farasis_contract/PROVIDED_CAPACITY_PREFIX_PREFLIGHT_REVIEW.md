# 提供容量前缀构建：独立只读工程验收

日期：2026-10-21。**结论：PASS，限固定32-source前缀/支持构建的人工验收；未发现阻断该有界构建的实现问题。** 不代表32例真实可用、模型有效、标准SOH或在线可得性已经认证。本次没有运行真实prepare/run，没有打开新真实sensor/RPT，没有fit、scaler、优化器或git操作。

## 实际核验身份与运行

|文件|SHA256|
|---|---|
|`scripts/prepare_farasis_provided_capacity_prefixes.py`|`e1ecd68d473618ac2a2b15649e514b8d812f4923d502a2896bcc629f7bfd349c`|
|`tests/test_farasis_provided_capacity_prefixes.py`|`1471bdd597f71ff2583432fdc6835496652d074b062e886351fce9ad3bc9efac`|
|`PROVIDED_CAPACITY_PREFIX_PROTOCOL.md`|`cb3f8a3b214f353b34e6543d9fd92f1c1c13980d5f6e8eec2c3d19c1ba468f22`|
|`PROVIDED_CAPACITY_PREFIX_ACCEPTANCE.json`|`807f6a6596065ab67a52fcafced377c4b143d3100bf110f7dc448635da425450`|

独立执行同一人工测试文件：**34/34 PASS，1.54秒**，使用隔离人工临时目录`.cache/autonomous_research_20261020/artificial_ml_methods_provided_capacity_prefixes_final`。未新增测试集合或真实调试。此前未补完整验收身份的版本独立33/33 PASS；最终版仅增加test/acceptance身份绑定及其fail-closed验收后再核上述34项，旧SHA不用于本最终结论。

## 审查通过的边界

1. prepare在加载队列元数据之前核人工验收记录中的builder/test/protocol精确哈希；identity另绑定该验收文件、测试、manifest及两个冻结helper。run核锁、角色、固定字段、官方更新版本及文件SHA后才读取数值。完整32例/18组及组fold按元数据固定，不因后续可构造性重排。
2. 初始0提供记录唯一是事前登记的全表产品约束；其测量时间必须落在观测到的同编号连续episode内。跨source同rpt不拆段；离开后的首个不同rpt记录才生成保守可得时刻r，c固定为r后7天，不借未来容量或覆盖滑动截点。
3. 全表未来非0重复记录不会改变已构造历史或INPUT。历史匹配限定到当前观测episode的时间支持；前缀内重复仍拒绝强配。未来重复和全部原行保留在TARGETS，不选择首/尾/高值修复。**初始0全局唯一是本合同的显式例外；改变产品schema不在保持同合同的后缀不变性承诺内。**
4. 首条t>c记录在episode闭合、I/V/T、积分和RAW选择之前返回；不会追溯地使c前未完成容量可用，也不进入合法前缀Arrow。RAW仅保存[r,c]的原生null/NaN-rpt行，nonnull解析失败不变成null。每通道原始缺失保持None及有效mask，不用0伪造数值。RAW_support_mask表示存在候选行，不保证每通道均有数值；应结合有效计数解释。
5. 测量时间、可得时间分别保存；latest measurement age与availability age区分，已知容量不被当成Q(c)。末行至c尾缺口只由已知c和最后合法时间计算，不借边界行时间或电流插值。Eobs沿用既定观测积分，不认证作者EFC。
6. 行数、sensor物理/Arrow预算及两个固定RPT预算耗尽登记PARTIAL；RPT表不完整时不打开sensor、不把截断表当完整目标。身份/实现异常写失败凭据并全链停止，claim不自动重试。已有DONE核artifact后恢复公开回执，不重读已完成source。
7. 同state fresh cache入口比较INPUT、events及数值RAW逐行重放；无sensor cache明确记无法重放，不能虚报PASS。它是缓存/实现一致性核验，**不是第二数值算法**。
8. 未来目标与INPUT分包；h=0可保存但不计严格未来支持。启动支持按可构造、至少一条有限正已可得历史、至少两个不同严格未来时间、24电池/12组及固定fold非空计算；同时间重复行不增加形状监督。completion只表示支持，不授权训练。

## 仍须在真实结果后判断的事项

- 未来重复ID、目标语义冲突和不可构造材料均须如实审查。支持PASS或query_support屏蔽冲突行不等于单一容量产品冲突已被合法修复；不得在没有新合同的情况下择优保留标签或自动启动拟合。
- 32例实际覆盖、有效历史、RAW数值支持、预算终止比例、未来标签支持以及磁盘空间仍待真实执行。人工case不提供这些事实。
- 离开episode后可得仍是保守离线产品假设，不认证测试成功、统一标准条件或实际在线发布。固定字节预算不保证Parquet内部解码量；opaque SHA读取与受限数值I/O分账。

优势是可确定性检查前缀因果边界、版本/角色身份及可恢复凭据，且不依赖额外训练。风险主要是离线可得假设、原组数少及缺段；这些限制解释与支持，不能靠共享风险相互抵消。实现人工验收置信度高，真实数据可行性和预测增量尚未作结论。
