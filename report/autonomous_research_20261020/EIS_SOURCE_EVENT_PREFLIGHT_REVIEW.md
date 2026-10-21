# EIS 两源电池36事件：独立静态验收

2026-10-21。**所读协议、实现和人工测试定义一致；未发现当前有限事件资格的执行前阻断。** 此意见仅限固定两源电池的 formation 与各4个早期普通 cycle，不认证预测样本、事前命令、标准SOH、模型效果或全资源健康。

## 已核关键路径

|要求|静态核查结果|
|---|---|
|先选全部36成员|`source_binding`核固定header清单/回执哈希、已完成归档记录、长度与中央目录；`select_events`只复用这两cell及其原normal block/channel，构造formation两件+steps01–16。完整键集、重复/另一channel歧义及单2MiB/合计32MiB声明预算均在成员payload打开前检查。无第三cell或later block替换。|
|准备与执行身份|prepare只登记metadata选择与执行锁；run独占CLAIM，并重核script/tests/protocol、旧阶段身份、归档stat/目录、选择及限额。没有联网、作者代码导入、fit/forward、自动重试或自动补选。|
|实际读取预算|每固定成员最多一次打开，分块读取到目录声明长度，同时检查单成员2MiB和总32MiB逻辑返回余量；不额外读未选成员或全归档testzip。ZipExtFile EOF/CRC无异常后才标`full_member_crc_checked=True`；CRC异常保留失败状态，不能计为通过。逻辑返回上限不是ZIP内部解压/物理IO仪表认证。|
|失败与支持|逐成员解析或CRC失败保留原始文件/已返回片段与错误，继续剩余**原固定集合**。失败不生成有效array，不将较后成功成员改成较前cycle。`compare_events`始终生成8个原始cycle键；缺件相邻边界记不可用，不跨缺件跳接时钟。全局完成状态明确区分有无成员失败，不把完成读取尝试等同全部资格通过。|
|schema与原值|精确UTF-8/header/列宽/末空列，逐字段finite检查；不重命名、插值、填补或静默删异常行。解析成功的时钟回退/重复保持原数组并记录；原始字节私存，解析失败也保留其字节证据。频率重复、非正值、负虚部符号及ordered-grid精确/容差关系只作描述，没有自动变成可用性mask。|
|容量与积分|放电筛选严格为`I<0 且 ox/red==0`，取最后匹配行Capacity；按连续筛选run计算`-trapz(I_mA,t_s)/3600`，单位mAh。分离run不桥接；容量增量与积分只描述差值，不按差值筛样本。时钟回退仍作为record-order有符号积分描述，明确不认证物理暴露量，不能当校正后的正向时间积分。|
|公开信息|公开汇总只有匿名计数、状态/异常类型、哈希和限制；不含原cell、成员路径、Q/I/EIS个体值或命令推断。原数组、事件比较和错误全文均私有。人工fixture有相应禁止泄露断言，但本代理未运行。|

准备/运行都会读取ZIP中央目录，是协议允许的metadata操作；**本代理审查自身没有打开ZIP或调用这些入口**。旧完整ZIP SHA/MD5来自已完成获取回执，本阶段只复用固定身份、文件stat和目录关联，代码也标明`fresh_whole_archive_hash_computed=False`；本次不是全归档重新哈希或独立完整性证明。

## 20项人工验收的范围

实现者报告20/20纯人工测试通过；本代理静态阅读其定义，**没有重复执行**。覆盖缺事件不换later block、重复/异channel拒绝、metadata单/总预算在payload打开前阻断、精确header拒绝、非法数值不静默mask、回退时钟不改原值、mA·s换mAh、休息分隔run、频率不平均、8cycle不压缩、grid容差区分、单次claim、旧header改变先停止、CRC失败不计通过且继续固定剩余成员。mock只证明人工路径，不证明真实36成员均成功。

优势是固定支持、失败保留和角色/单位检查可审计。风险是两cell首4cycle的范围有限、仪器时钟可能重置、完整成员解码仍不认证现场发布时间；这些应限制结论，不能用来无限阻断“给定实际电流代理”的离线容量条件预测。后者须另立明确的信息合同，不能直接重命名为事前命令或内在健康研究。本阶段保存的数组是资格材料，**不是已经构造好的部署前缀输入**。

## 精确身份与执行边界

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/qualify_eis_source_events.py`|`71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c`|
|`tests/test_eis_source_event_qualification.py`|`e0d7731ed82d1c0d7b4882e2b6237998eaf33efa2a66a921881600ba304c1477`|
|`EIS_SOURCE_EVENT_QUALIFICATION_PROTOCOL.md`|`dffeeb42478d5ccb88a8964e6f3923aa33cb08c1f28bd3f3b8aef0def31709d9`|

本代理新增仅此报告；未修改协议、实现或测试。真实ZIP/成员/数组/标签访问、脚本及测试执行、网络、模型、fit/优化和Git操作均0。静态路径判断置信度高，真实prepare/run与事件结果尚未由本审查认证。
